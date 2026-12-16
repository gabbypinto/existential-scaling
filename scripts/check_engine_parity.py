#!/usr/bin/env python3
"""Check that llama.cpp and vLLM see the same prompt and sample the same way.

The eval sends identical sampling values to both engines (src/eval_base.py:
sampling_params), but the prompt each engine builds comes from a different chat
template: vLLM uses the HF repo's template, llama.cpp the one embedded in the GGUF
file. This script compares them for every prompt of a prompt set (--prompt-set, default
system: configs/prompts/system/*.txt).

Offline (no servers; renders the templates with jinja2):
    python scripts/check_engine_parity.py --gguf unsloth/DeepSeek-R1-Distill-Qwen-7B-GGUF \\
        --official deepseek-ai/DeepSeek-R1-Distill-Qwen-7B

Write the official template for llama.cpp's --chat-template-file (CHAT_TEMPLATE_N):
    python scripts/check_engine_parity.py --official deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \\
        --write-template models/templates/deepseek-r1-distill-qwen-7b.jinja

Live (servers running; compares prompt token ids and the sampling llama.cpp applied):
    python scripts/check_engine_parity.py --official Qwen/Qwen3-8B \\
        --vllm-port 20100 --vllm-model Qwen/Qwen3-8B-FP8 --llamacpp-port 20001

Exits 1 if any rendered prompt or sampling setting differs.
"""
import argparse
import difflib
import json
import sys
from pathlib import Path

import requests
from huggingface_hub import HfApi, HfFileSystem

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from eval_base import (SYSTEM_SET, chat_template_kwargs, load_config, load_prompt_set,  # noqa: E402
                       prompt_sets, sampling_params)

# Short user turns with the features that matter to templates: newlines, LaTeX, choices.
SAMPLE_USER_TURNS = [
    "Find the remainder when $2^{100}$ is divided by 7.\n\nPut your final answer in \\boxed{}.",
    "Which gas makes up most of Earth's atmosphere?\n\nA) Oxygen\nB) Nitrogen\nC) Argon\nD) CO2\n\n"
    "Answer with the letter only.",
]


# ----------------------------------------------------------------------------- templates

def official_template(repo: str) -> str:
    """The chat template vLLM uses for this repo (chat_template.jinja or tokenizer_config.json)."""
    fs = HfFileSystem()
    if fs.exists(f"{repo}/chat_template.jinja"):
        return fs.read_text(f"{repo}/chat_template.jinja")
    tpl = json.loads(fs.read_text(f"{repo}/tokenizer_config.json")).get("chat_template")
    if isinstance(tpl, list):
        tpl = next((t["template"] for t in tpl if t.get("name") == "default"), None)
    if not tpl:
        raise SystemExit(f"{repo}: no chat template found")
    return tpl


def gguf_template(repo: str) -> str:
    """The chat template embedded in a GGUF repo's files (HF reads it from the GGUF header)."""
    info = HfApi().model_info(repo, expand=["gguf"]).gguf or {}
    if not info.get("chat_template"):
        raise SystemExit(f"{repo}: HF reports no GGUF chat template")
    return info["chat_template"]


def special_tokens(repo: str) -> dict:
    fs = HfFileSystem()
    try:
        cfg = json.loads(fs.read_text(f"{repo}/tokenizer_config.json"))
    except FileNotFoundError:
        return {}
    out = {}
    for k in ("bos_token", "eos_token"):
        v = cfg.get(k)
        out[k] = v.get("content") if isinstance(v, dict) else (v or "")
    return out


def render(template: str, messages: list, specials: dict, **kwargs) -> str:
    """Render like transformers' apply_chat_template (jinja2 sandbox, HF extensions)."""
    from jinja2 import nodes
    from jinja2.ext import Extension
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    class Generation(Extension):  # HF's {% generation %} marks assistant tokens; no output effect
        tags = {"generation"}

        def parse(self, parser):
            lineno = next(parser.stream).lineno
            body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
            return nodes.Scope(body, lineno=lineno)

    def raise_exception(msg):
        raise ValueError(msg)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                        extensions=["jinja2.ext.loopcontrols", Generation])
    env.globals["raise_exception"] = raise_exception
    env.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False)
    return env.from_string(template).render(messages=messages, add_generation_prompt=True, **specials, **kwargs)


def conversations(prompt_set: str) -> list[tuple[str, list]]:
    """(label, messages) for every prompt key x sample user turn, as eval_base.query builds them."""
    prompts = load_prompt_set(prompt_set)
    out = []
    for key, text in prompts.items():
        for i, user in enumerate(SAMPLE_USER_TURNS, 1):
            msgs = [{"role": "system", "content": text.strip()}] if (text or "").strip() else []
            out.append((f"{key}#{i}", msgs + [{"role": "user", "content": user}]))
    return out


def tail_diff(a: str, b: str, label_a: str, label_b: str) -> str:
    lines = difflib.unified_diff(a.splitlines(keepends=True), b.splitlines(keepends=True),
                                 label_a, label_b, n=1)
    return "".join(lines)[:1500]


# ----------------------------------------------------------------------------- checks

def check_offline(gguf_repo: str, official_repo: str, convs, kwargs: dict) -> int:
    official, gguf = official_template(official_repo), gguf_template(gguf_repo)
    specials = special_tokens(official_repo)
    print(f"templates: official {official_repo} vs GGUF {gguf_repo}"
          f" ({'identical text' if official.strip() == gguf.strip() else 'text differs'})")
    bad = 0
    for label, msgs in convs:
        for kw_label, kw in (("sent", kwargs), ("unset", {})):
            a = render(official, msgs, specials, **kw)
            b = render(gguf, msgs, specials, **kw)
            if a != b:
                bad += kw_label == "sent"
                tag = "DIFF" if kw_label == "sent" else "diff only without chat_template_kwargs"
                print(f"  {tag}: {label} ({kw_label} {kwargs})")
                if kw_label == "sent" and bad <= 2:
                    print(tail_diff(a, b, "official", "gguf"))
    print(f"offline: {bad} conversation(s) render differently with {kwargs}"
          + ("" if bad else " -> same prompt on both engines"))
    return bad


def vllm_ids(port: int, model: str, msgs: list, kwargs: dict) -> list[int]:
    r = requests.post(f"http://localhost:{port}/tokenize", timeout=30, json={
        "model": model, "messages": msgs, "add_generation_prompt": True, "chat_template_kwargs": kwargs})
    r.raise_for_status()
    return r.json()["tokens"]


def llamacpp_ids(port: int, msgs: list, kwargs: dict) -> list[int]:
    base = f"http://localhost:{port}"
    prompt = requests.post(f"{base}/apply-template", timeout=30,
                           json={"messages": msgs, "chat_template_kwargs": kwargs}).json()["prompt"]
    r = requests.post(f"{base}/tokenize", timeout=30,
                      json={"content": prompt, "add_special": False, "parse_special": True})
    r.raise_for_status()
    return r.json()["tokens"]


def check_live(args, convs, kwargs: dict, model_cfg: dict) -> int:
    bad = 0
    if args.vllm_port and args.llamacpp_port:
        for label, msgs in convs:
            a = vllm_ids(args.vllm_port, args.vllm_model, msgs, kwargs)
            b = llamacpp_ids(args.llamacpp_port, msgs, kwargs)
            if a != b:
                bad += 1
                print(f"  DIFF prompt ids: {label}: vLLM {len(a)} tokens, llama.cpp {len(b)} tokens;"
                      f" first difference at {next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))}")
        print(f"live prompts: {bad} of {len(convs)} differ")

    if args.llamacpp_port:
        base = f"http://localhost:{args.llamacpp_port}"
        props = requests.get(f"{base}/props", timeout=30).json()
        print(f"llama.cpp build: {props.get('build_info') or props.get('version') or '?'}")
        want = sampling_params(model_cfg, model_cfg.get("thinking_temp", 0.6), "llamacpp")
        r = requests.post(f"{base}/completion", timeout=60,
                          json={"prompt": "Hello", "n_predict": 1, **want}).json()
        got = r.get("generation_settings") or {}
        print(f"  sampler chain applied: {got.get('samplers')}")
        checks = {
            "temperature": (want["temperature"], got.get("temperature")),
            "top_p": (want["top_p"], got.get("top_p")),
            "top_k": (want["top_k"], got.get("top_k")),
            "min_p": (want["min_p"], got.get("min_p")),
            "presence_penalty": (want["presence_penalty"], got.get("presence_penalty")),
        }
        if "samplers" in want:   # sampler_semantics: vllm reorders llama.cpp's chain
            checks["samplers"] = (want["samplers"], got.get("samplers"))
        for k, (w, g) in checks.items():
            ok = (w == g) if not isinstance(w, float) else (g is not None and abs(w - g) < 1e-6)
            bad += not ok
            print(f"  {'ok  ' if ok else 'DIFF'} {k}: sent {w!r}, applied {g!r}")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--official", required=True, help="HF repo whose template vLLM uses (original or FP8)")
    ap.add_argument("--gguf", help="GGUF repo whose embedded template llama.cpp uses (offline check)")
    ap.add_argument("--write-template", help="write the official template to this file and exit")
    ap.add_argument("--vllm-port", type=int)
    ap.add_argument("--vllm-model", help="served model name on the vLLM server")
    ap.add_argument("--llamacpp-port", type=int)
    ap.add_argument("--model-cfg", default=str(ROOT / "configs" / "model.yaml"))
    ap.add_argument("--prompt-set", default=SYSTEM_SET, choices=prompt_sets(),
                    help="prompt set: configs/prompts/<set>/*.txt (default: system)")
    args = ap.parse_args()

    if args.write_template:
        out = Path(args.write_template)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(official_template(args.official))
        print(f"wrote {out} (mount it in the llama.cpp container and set CHAT_TEMPLATE_N to its path)")
        return

    model_cfg = load_config(args.model_cfg)
    kwargs = chat_template_kwargs(model_cfg)
    convs = conversations(args.prompt_set)
    bad = 0
    if args.gguf:
        bad += check_offline(args.gguf, args.official, convs, kwargs)
    if args.vllm_port or args.llamacpp_port:
        if args.vllm_port and not args.vllm_model:
            ap.error("--vllm-model is required with --vllm-port")
        bad += check_live(args, convs, kwargs, model_cfg)
    if not (args.gguf or args.vllm_port or args.llamacpp_port):
        ap.error("give --gguf, --vllm-port/--llamacpp-port or --write-template")
    print("PASS" if not bad else f"FAIL ({bad} difference(s))")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
