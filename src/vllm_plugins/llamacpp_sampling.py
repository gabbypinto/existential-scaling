"""vLLM logits processor that samples the way llama.cpp's server does by default.

Why: the phase-1 runs used llama.cpp. Its default sampler chain is

    penalties -> top_k -> top_p -> min_p -> temperature -> sample

with presence/frequency penalties over the last `penalty_last_n` (64) tokens of the
sequence, prompt included. vLLM instead applies temperature before min_p/top_k/top_p
and penalises every output token. With this processor a vLLM run reproduces the
llama.cpp distribution, so re-runs on vLLM stay comparable with the kept llama.cpp data.

How: custom processors run on the raw logits before temperature, min_p and top-k/top-p.
This processor applies llama.cpp's penalties and masks every token outside llama.cpp's
top_k/top_p/min_p set to -inf; vLLM then divides by the temperature and samples. The
request must switch vLLM's own truncation and penalties off (top_k 0, top_p 1, min_p 0,
presence/frequency 0), which validate_params enforces. On model runner V2, thinking-budget
forcing runs after this processor, so forced tokens still win; on V1 builds, check that
with a small-budget request (see the V100 smoke test).

Two vLLM interfaces, one per engine build; LlamaCppSampling is whichever one the
installed vLLM has:
- model runner V2 (vLLM v0.31, the DGX Sparks): LlamaCppSamplingMRv2, which reads the
  token history from the runner's GPU token table.
- V1 (older builds such as 1Cat-vLLM on the V100s): LlamaCppSamplingV1, which keeps each
  request's prompt ids and live output-id list from the batch updates.

Load:     vllm serve ... --logits-processors llamacpp_sampling:LlamaCppSampling
          (this folder on PYTHONPATH; docker-compose mounts it at /vllm_plugins)
Request:  "vllm_xargs": {"llamacpp_sampling": 1, "lc_top_k": 20, "lc_top_p": 0.95,
                         "lc_min_p": 0.05, "lc_presence": 1.5, "lc_frequency": 0.0,
                         "lc_last_n": 64}
"""
from __future__ import annotations

import enum
import logging
from dataclasses import dataclass

import numpy as np
import torch

# vLLM is only present inside the server container; unit tests run without it.
try:
    from vllm.v1.worker.gpu.sample.logits_processor import LogitsProcessor as MRv2LogitsProcessor
except ImportError:
    MRv2LogitsProcessor = None
try:
    from vllm.v1.sample.logits_processor.interface import LogitsProcessor as V1LogitsProcessor
    from vllm.v1.sample.logits_processor.interface import MoveDirectionality
except ImportError:
    V1LogitsProcessor = None

    class MoveDirectionality(enum.Enum):   # same names as vLLM's
        UNIDIRECTIONAL = enum.auto()
        SWAP = enum.auto()

XARG_SWITCH = "llamacpp_sampling"
NEG_INF = float("-inf")
logger = logging.getLogger("vllm.llamacpp_sampling")


@dataclass(frozen=True)
class LlamaCppParams:
    top_k: int = 40          # llama.cpp defaults (common/common.h); <= 0 = all tokens
    top_p: float = 0.95
    min_p: float = 0.05
    presence: float = 0.0
    frequency: float = 0.0
    last_n: int = 64         # penalty window (tokens); 0 = no penalties

    @classmethod
    def from_xargs(cls, xargs: dict) -> "LlamaCppParams":
        d = cls()
        p = cls(
            top_k=int(xargs.get("lc_top_k", d.top_k)),
            top_p=float(xargs.get("lc_top_p", d.top_p)),
            min_p=float(xargs.get("lc_min_p", d.min_p)),
            presence=float(xargs.get("lc_presence", d.presence)),
            frequency=float(xargs.get("lc_frequency", d.frequency)),
            last_n=int(xargs.get("lc_last_n", d.last_n)),
        )
        if not (0.0 < p.top_p <= 1.0 and 0.0 <= p.min_p < 1.0 and p.last_n >= 0):
            raise ValueError(f"{XARG_SWITCH}: out-of-range parameters {p}")
        return p


def penalty_windows(all_token_ids: torch.Tensor, slots: torch.Tensor, pos: torch.Tensor,
                    input_ids: torch.Tensor, last_n: torch.Tensor, n_max: int):
    """Token ids [rows, n_max] of each row's last `last_n` tokens, up to and including
    the token at `pos` (the current input; the prompt counts too, as in llama.cpp), and
    a mask of which entries are real."""
    offs = torch.arange(n_max, device=pos.device)
    p = pos[:, None] - offs[None, :]                                   # pos, pos-1, ...
    valid = (p >= 0) & (offs[None, :] < last_n[:, None])
    toks = all_token_ids[slots[:, None], p.clamp(min=0)].long()
    toks[:, 0] = input_ids.long()
    return toks, valid


def llamacpp_filter(logits: torch.Tensor, windows, valid, top_k: torch.Tensor, top_p: torch.Tensor,
                    min_p: torch.Tensor, presence: torch.Tensor, frequency: torch.Tensor,
                    kmax: int) -> torch.Tensor:
    """Rows of raw logits -> llama.cpp's penalised logits with every token outside its
    top_k -> top_p -> min_p candidates at -inf (a new tensor; temperature not applied).
    top_k must already be in 1..vocab; kmax = its max (a host int, to avoid a sync)."""
    out = logits.clone()
    if windows is not None:   # 1. penalties: logit -= count * frequency + (count > 0) * presence
        counts = torch.zeros_like(out).scatter_add_(1, windows, valid.to(out.dtype))
        out -= counts * frequency[:, None] + (counts > 0).to(out.dtype) * presence[:, None]

    vals, idx = torch.topk(out, kmax, dim=-1)                          # 2. top_k (sorted)
    keep = (torch.arange(kmax, device=out.device)[None, :] < top_k[:, None]) & torch.isfinite(vals)
    probs = torch.softmax(vals.masked_fill(~keep, NEG_INF), dim=-1)   # 3. top_p over the top-k set
    before = torch.cumsum(probs, dim=-1) - probs
    keep &= (before < top_p[:, None]) | (top_p[:, None] >= 1.0)       #    crossing token kept
    keep &= vals >= vals[:, :1] + torch.log(min_p)[:, None]           # 4. p_i >= min_p * p_max
    keep[:, 0] = True                                                 # min_keep = 1

    res = torch.full_like(out, NEG_INF)
    return res.scatter_(1, idx, vals.masked_fill(~keep, NEG_INF))


def validate_request(sampling_params) -> None:
    xargs = sampling_params.extra_args or {}
    if not xargs.get(XARG_SWITCH):
        return
    LlamaCppParams.from_xargs(xargs)
    clashes = {
        "top_k": sampling_params.top_k not in (0, -1),
        "top_p": sampling_params.top_p != 1.0,
        "min_p": sampling_params.min_p != 0.0,
        "presence_penalty": sampling_params.presence_penalty != 0.0,
        "frequency_penalty": sampling_params.frequency_penalty != 0.0,
        "repetition_penalty": sampling_params.repetition_penalty != 1.0,
    }
    bad = [k for k, v in clashes.items() if v]
    if bad:
        raise ValueError(f"{XARG_SWITCH}: turn off vLLM's own {', '.join(bad)} "
                         "(the processor applies llama.cpp's versions)")


class LlamaCppSamplingMRv2(MRv2LogitsProcessor or object):
    """Model runner V2 interface (vLLM v0.31)."""

    # rows of self.params: top_k (resolved to 1..vocab), top_p, min_p, presence, frequency, last_n
    TOP_K, TOP_P, MIN_P, PRESENCE, FREQUENCY, LAST_N = range(6)

    @classmethod
    def validate_params(cls, sampling_params) -> None:
        validate_request(sampling_params)

    def __init__(self, vllm_config, req_states):
        self.req_states = req_states
        self.vocab = req_states.vocab_size
        n = req_states.max_num_reqs
        self.active = np.zeros(n, dtype=bool)
        self.params = np.zeros((6, n), dtype=np.float32)
        self.active_gpu = torch.zeros(n, dtype=torch.bool, device=req_states.device)
        self.params_gpu = torch.zeros((6, n), dtype=torch.float32, device=req_states.device)
        self._dirty = False

    def add_request(self, req_idx: int, sampling_params) -> bool:
        xargs = sampling_params.extra_args or {}
        on = bool(xargs.get(XARG_SWITCH))
        self.active[req_idx] = on
        if on:
            p = LlamaCppParams.from_xargs(xargs)
            k = self.vocab if p.top_k <= 0 else min(p.top_k, self.vocab)
            self.params[:, req_idx] = (k, p.top_p, p.min_p, p.presence, p.frequency, p.last_n)
        self._dirty = True
        return on

    def apply_staged_writes(self) -> None:
        if self._dirty:
            self.active_gpu.copy_(torch.from_numpy(self.active))
            self.params_gpu.copy_(torch.from_numpy(self.params))
            self._dirty = False

    def apply(self, logits: torch.Tensor, ctx) -> torch.Tensor:
        act = self.active[ctx.idx_mapping_np]
        if not act.any():
            return logits
        host = self.params[:, ctx.idx_mapping_np[act]]                 # host-side maxima: no sync
        kmax = int(host[self.TOP_K].max())
        n_max = int(host[self.LAST_N].max())
        use_pen = n_max > 0 and bool(host[self.PRESENCE].any() or host[self.FREQUENCY].any())

        slots = ctx.expanded_idx_mapping.long()
        prm = self.params_gpu[:, slots]
        windows = valid = None
        if use_pen:
            windows, valid = penalty_windows(self.req_states.all_token_ids.gpu, slots, ctx.pos.long(),
                                             ctx.input_ids, prm[self.LAST_N].long(), n_max)
        new = llamacpp_filter(logits, windows, valid, prm[self.TOP_K].long(), prm[self.TOP_P],
                              prm[self.MIN_P], prm[self.PRESENCE], prm[self.FREQUENCY], kmax)
        logits.copy_(torch.where(self.active_gpu[slots][:, None], new, logits))
        return logits


class LlamaCppSamplingV1(V1LogitsProcessor or object):
    """V1 interface (older vLLM builds, e.g. 1Cat-vLLM). Rows are persistent-batch indices;
    each active row keeps its params, prompt ids and the request's live output-id list."""

    @classmethod
    def validate_params(cls, sampling_params) -> None:
        validate_request(sampling_params)

    def __init__(self, vllm_config, device, is_pin_memory=False):
        self.device = device
        self.rows: dict[int, tuple[LlamaCppParams, list, list]] = {}
        self._warned = False

    def is_argmax_invariant(self) -> bool:
        return False          # penalties can change the argmax

    def update_state(self, batch_update) -> None:
        """Apply removed, then added, then moved, the order vLLM documents."""
        if not batch_update:
            return
        for i in batch_update.removed:
            self.rows.pop(i, None)
        for index, params, *ids in batch_update.added:
            prompt, output = (None, ids[0]) if len(ids) == 1 else ids   # older builds: no prompt ids
            xargs = params.extra_args or {}
            if xargs.get(XARG_SWITCH):
                self.rows[index] = (LlamaCppParams.from_xargs(xargs), prompt or [], output)
            else:
                self.rows.pop(index, None)
        for a, b, direction in batch_update.moved:
            ra, rb = self.rows.pop(a, None), self.rows.pop(b, None)
            if ra is not None:
                self.rows[b] = ra
            if rb is not None and getattr(direction, "name", direction) == "SWAP":
                self.rows[a] = rb

    def _window(self, p: LlamaCppParams, prompt: list, output: list) -> list:
        """The last last_n tokens of prompt + output (the newest token included)."""
        tail = list(output[-p.last_n:]) if p.last_n else []
        if len(tail) < p.last_n and prompt:
            tail = list(prompt[-(p.last_n - len(tail)):]) + tail
        return tail

    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        rows = sorted(i for i in self.rows if i < logits.shape[0])
        if not rows:
            return logits
        vocab = logits.shape[1]
        ps = [self.rows[i][0] for i in rows]
        ks = [vocab if p.top_k <= 0 else min(p.top_k, vocab) for p in ps]
        n_max = max(p.last_n for p in ps)
        windows = valid = None
        if n_max > 0 and any(p.presence or p.frequency for p in ps):
            ids = np.zeros((len(rows), n_max), dtype=np.int64)
            ok = np.zeros((len(rows), n_max), dtype=bool)
            for r, i in enumerate(rows):
                p, prompt, output = self.rows[i]
                w = np.asarray(self._window(p, prompt, output), dtype=np.int64)
                good = (w >= 0) & (w < vocab)
                if not good.all() and not self._warned:
                    self._warned = True   # e.g. async scheduling's placeholder for the in-flight token
                    logger.warning("llamacpp_sampling: penalty window held %d invalid token ids "
                                   "(placeholders?); they were skipped", int((~good).sum()))
                ids[r, :len(w)] = np.where(good, w, 0)
                ok[r, :len(w)] = good
            windows = torch.from_numpy(ids).to(logits.device)
            valid = torch.from_numpy(ok).to(logits.device)
        prm = torch.tensor([[p.top_p, p.min_p, p.presence, p.frequency] for p in ps],
                           dtype=torch.float32).T.to(logits.device)
        idx = torch.tensor(rows, device=logits.device)
        logits[idx] = llamacpp_filter(logits[idx], windows, valid, torch.tensor(ks, device=logits.device),
                                      prm[0], prm[1], prm[2], prm[3], max(ks)).to(logits.dtype)
        return logits


# The class vllm serve loads (--logits-processors llamacpp_sampling:LlamaCppSampling): the
# interface the installed vLLM has, preferring model runner V2. Without vLLM (unit tests)
# it is the MRv2 class; tests use LlamaCppSamplingV1 by name.
LlamaCppSampling = LlamaCppSamplingV1 if (MRv2LogitsProcessor is None and V1LogitsProcessor is not None) \
    else LlamaCppSamplingMRv2
