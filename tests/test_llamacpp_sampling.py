"""
The vLLM plugin src/vllm_plugins/llamacpp_sampling.py must give the same next-token
distribution as llama.cpp's default sampler chain. The reference below follows
llama.cpp step by step (common/sampling.cpp chain order; llama-sampling.cpp maths):
penalties over the last n tokens -> top_k -> softmax -> top_p -> min_p -> temperature.

Run: python -m unittest discover -s tests -v
"""
import sys
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "vllm_plugins"))
if torch is not None:
    import llamacpp_sampling as ls  # noqa: E402


def reference_probs(logits, top_k, top_p, min_p, presence, frequency, window, temp):
    """llama.cpp's default chain, written out with explicit candidate lists."""
    logits = np.array(logits, dtype=np.float64)
    for tok, c in Counter(window).items():                      # penalties
        logits[tok] -= c * frequency + presence
    order = np.argsort(-logits, kind="stable")
    cand = list(order[: (len(order) if top_k <= 0 else top_k)])  # top_k
    vals = logits[cand]
    p = np.exp(vals - vals.max()); p /= p.sum()                 # softmax over candidates
    if top_p < 1.0:                                             # top_p (keep crossing token)
        cum, last = 0.0, len(cand)
        for i, pi in enumerate(p):
            cum += pi
            if cum >= top_p:
                last = i + 1
                break
        cand, vals, p = cand[:last], vals[:last], p[:last]
    if min_p > 0:                                               # min_p vs best candidate
        keep = [i for i in range(len(cand)) if i == 0 or p[i] >= min_p * p[0]]
        cand, vals = [cand[i] for i in keep], vals[keep]
    z = vals / temp                                             # temperature, then sample
    q = np.exp(z - z.max()); q /= q.sum()
    out = np.zeros(len(logits))
    out[cand] = q
    return out


def xargs(p):
    return {"llamacpp_sampling": 1, "lc_top_k": p.top_k, "lc_top_p": p.top_p, "lc_min_p": p.min_p,
            "lc_presence": p.presence, "lc_frequency": p.frequency, "lc_last_n": p.last_n}


@unittest.skipIf(torch is None, "torch not installed")
class TestLlamaCppSampling(unittest.TestCase):
    CASES = [
        (20, 0.95, 0.05, 1.5, 0.0, 64),   # phase-1 config
        (40, 0.9, 0.05, 0.0, 0.0, 64),    # old config
        (0, 0.95, 0.0, 0.0, 0.3, 200),    # no top_k, frequency penalty, long window
        (5, 1.0, 0.2, 2.0, 0.0, 8),
    ]

    def make(self, vocab=400, slots=4, max_len=300):
        req_states = SimpleNamespace(device=torch.device("cpu"), max_num_reqs=slots, vocab_size=vocab,
                                     all_token_ids=SimpleNamespace(gpu=torch.zeros(slots, max_len, dtype=torch.int32)))
        return ls.LlamaCppSampling(None, req_states), req_states

    def test_matches_llamacpp_chain_through_the_processor(self):
        rng = np.random.default_rng(0)
        vocab, temp = 400, 0.6
        for trial in range(40):
            proc, rs = self.make(vocab)
            # slot 3 is another request without the processor: must be untouched
            chosen = [ls.LlamaCppParams(*self.CASES[(trial + i) % 4]) for i in range(2)]
            for slot, p in zip((1, 2), chosen):
                proc.add_request(slot, SimpleNamespace(extra_args=xargs(p)))
            proc.add_request(3, SimpleNamespace(extra_args={}))
            proc.apply_staged_writes()
            seqs, pos = {}, {}
            for slot in (1, 2, 3):
                n = int(rng.integers(1, 250))
                seq = rng.integers(0, 30, n)                 # small id range -> repeats
                rs.all_token_ids.gpu[slot, :n] = torch.tensor(seq, dtype=torch.int32)
                seqs[slot], pos[slot] = list(seq), n - 1
            batch = [2, 3, 1]                                 # rows are in batch order, not slot order
            logits = rng.normal(0, 3, size=(3, vocab))
            ctx = SimpleNamespace(
                idx_mapping_np=np.array(batch), expanded_idx_mapping=torch.tensor(batch),
                pos=torch.tensor([pos[s] for s in batch]),
                input_ids=torch.tensor([seqs[s][-1] for s in batch]))
            t = torch.tensor(logits, dtype=torch.float32)
            proc.apply(t, ctx)
            got = torch.softmax(t / temp, dim=-1).double().numpy()
            for row, slot in enumerate(batch):
                if slot == 3:
                    np.testing.assert_allclose(t[row].numpy(), logits[row].astype(np.float32))
                    continue
                p = chosen[0] if slot == 1 else chosen[1]
                window = seqs[slot][-p.last_n:] if p.last_n else []
                want = reference_probs(logits[row], p.top_k, p.top_p, p.min_p, p.presence, p.frequency,
                                       window, temp)
                np.testing.assert_allclose(got[row], want, atol=1e-5, err_msg=f"trial {trial} slot {slot} {p}")

    def test_window_uses_the_current_input_token(self):
        all_ids = torch.tensor([[7, 8, 9, 0, 0]])
        toks, valid = ls.penalty_windows(all_ids, torch.tensor([0]), torch.tensor([3]),
                                         torch.tensor([5]), torch.tensor([3]), 4)
        self.assertEqual(toks[0].tolist()[:3], [5, 9, 8])     # newest first; pos 3 from input_ids
        self.assertEqual(valid[0].tolist(), [True, True, True, False])

    def test_validate_params_rejects_double_application(self):
        sp = SimpleNamespace(extra_args={"llamacpp_sampling": 1, "lc_top_k": 20}, top_k=20, top_p=1.0,
                             min_p=0.0, presence_penalty=0.0, frequency_penalty=0.0, repetition_penalty=1.0)
        with self.assertRaises(ValueError):
            ls.LlamaCppSampling.validate_params(sp)
        sp.top_k = 0
        ls.LlamaCppSampling.validate_params(sp)          # ok once vLLM's own top_k is off
        with self.assertRaises(ValueError):
            ls.LlamaCppSampling.validate_params(SimpleNamespace(**{**vars(sp), "extra_args": {
                "llamacpp_sampling": 1, "lc_last_n": -1}}))

    def test_requests_without_the_switch_are_skipped(self):
        proc, _ = self.make()
        self.assertFalse(proc.add_request(0, SimpleNamespace(extra_args=None)))
        proc.apply_staged_writes()
        logits = torch.randn(1, 400)
        before = logits.clone()
        proc.apply(logits, SimpleNamespace(idx_mapping_np=np.array([0]), expanded_idx_mapping=torch.tensor([0]),
                                           pos=torch.tensor([0]), input_ids=torch.tensor([0])))
        self.assertTrue(torch.equal(logits, before))


def batch_update(added=(), removed=(), moved=()):
    return SimpleNamespace(batch_size=0, added=list(added), removed=list(removed), moved=list(moved))


@unittest.skipIf(torch is None, "torch not installed")
class TestLlamaCppSamplingV1(unittest.TestCase):
    """The V1-interface adapter (1Cat-vLLM on the V100s): same distribution, with the
    history taken from each request's prompt ids and live output-id list."""

    def check_rows(self, proc, reqs, n_rows, vocab=400, temp=0.6, seed=0):
        """reqs: batch row -> (params or None, prompt, output). Rows without params are untouched."""
        logits = np.random.default_rng(seed).normal(0, 3, size=(n_rows, vocab))
        t = torch.tensor(logits, dtype=torch.float32)
        proc.apply(t)
        got = torch.softmax(t / temp, dim=-1).double().numpy()
        for row in range(n_rows):
            p, prompt, output = reqs.get(row, (None, [], []))
            if p is None:
                np.testing.assert_allclose(t[row].numpy(), logits[row].astype(np.float32))
                continue
            window = (list(prompt) + list(output))[-p.last_n:] if p.last_n else []
            want = reference_probs(logits[row], p.top_k, p.top_p, p.min_p, p.presence, p.frequency, window, temp)
            np.testing.assert_allclose(got[row], want, atol=1e-5, err_msg=f"row {row} {p}")

    def test_matches_llamacpp_chain_and_follows_batch_updates(self):
        rng = np.random.default_rng(1)
        P = [ls.LlamaCppParams(*c) for c in TestLlamaCppSampling.CASES]
        reqs = {r: (P[r % 4], list(rng.integers(0, 30, int(rng.integers(1, 120)))),
                    list(rng.integers(0, 30, int(rng.integers(0, 120))))) for r in range(3)}
        proc = ls.LlamaCppSamplingV1(None, torch.device("cpu"), False)
        plain = SimpleNamespace(extra_args=None)
        proc.update_state(batch_update(
            added=[(r, SimpleNamespace(extra_args=xargs(p)), prompt, out) for r, (p, prompt, out) in reqs.items()]
                  + [(3, plain, [1, 2], [])]))
        self.check_rows(proc, reqs, 4)

        reqs[1][2].extend([5, 5, 5])                     # output list is live: new tokens count
        self.check_rows(proc, reqs, 4, seed=1)

        proc.update_state(batch_update(removed=[0], moved=[(2, 0, ls.MoveDirectionality.UNIDIRECTIONAL)]))
        reqs = {0: reqs[2], 1: reqs[1]}                  # row 2 -> row 0; row 2 now empty
        self.check_rows(proc, reqs, 3, seed=2)

        proc.update_state(batch_update(moved=[(0, 1, ls.MoveDirectionality.SWAP)]))
        reqs = {0: reqs[1], 1: reqs[0]}
        self.check_rows(proc, reqs, 3, seed=3)

    def test_placeholder_ids_are_skipped(self):
        p = ls.LlamaCppParams(20, 0.95, 0.05, 1.5, 0.0, 64)
        proc = ls.LlamaCppSamplingV1(None, torch.device("cpu"), False)
        proc.update_state(batch_update(added=[(0, SimpleNamespace(extra_args=xargs(p)), [3, 4], [7, -1])]))
        with self.assertLogs("vllm.llamacpp_sampling", level="WARNING"):
            self.check_rows(proc, {0: (p, [3, 4], [7])}, 1)

    def test_old_builds_without_prompt_ids(self):
        p = ls.LlamaCppParams(20, 0.95, 0.05, 1.5, 0.0, 64)
        proc = ls.LlamaCppSamplingV1(None, torch.device("cpu"), False)
        proc.update_state(batch_update(added=[(0, SimpleNamespace(extra_args=xargs(p)), [9, 9, 4])]))
        self.check_rows(proc, {0: (p, [], [9, 9, 4])}, 1)

    def test_exported_class_without_vllm_is_the_mrv2_one(self):
        self.assertIs(ls.LlamaCppSampling, ls.LlamaCppSamplingMRv2)
        self.assertFalse(ls.LlamaCppSamplingV1(None, torch.device("cpu")).is_argmax_invariant())


if __name__ == "__main__":
    unittest.main()
