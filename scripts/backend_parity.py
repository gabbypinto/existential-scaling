#!/usr/bin/env python3
r"""Backend parity: one model run on two engines, compared question by question.

Reads <logs-dir>/<benchmark>/<model>/<prompt>/round-*_results.json for two model folders
(A and B) and pairs their records by (prompt, round, question). It prints one row per
benchmark, pooled over all prompts:

  accuracy    share of correct answers on each engine, in %
  delta acc   B - A in points, with a 95% CI from a paired bootstrap over questions
              (a question's pairs across prompts and rounds move together)
  same        share of pairs where both engines got the same result
  delta tok   change in mean output tokens from A to B, in %

--per-prompt adds a row per prompt, the mean tokens, and the rows that stopped at the
token limit (finish_reason "length"). Engine labels come from the manifest's backend and
quantization.

It also writes two files for the paper to --out-dir (default .overleaf/data/appendix, in the
local Overleaf clone), which scripts/sync_overleaf.sh pushes to Overleaf:
  backend_parity_table.tex     the pooled table (booktabs), label tab:backend-parity
  backend_parity_numbers.tex   \newcommand macros for the numbers the appendix text cites,
                               e.g. \ParitySocialIqaDelta, \ParitySocialIqaCILo, \ParityPromptRowsCIZero

    python scripts/backend_parity.py --logs-dir data/parity_logs \
        --a ministral-3-3b-instruct-2512-gguf --b ministral-3-3b-instruct-2512-fp8 \
        --benchmarks social_iqa aa_omniscience
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import yaml

from paper_tex import esc, macro_name, newcommands, num, write_tex

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = ROOT / "configs" / "v1_manifest.yaml"
DEFAULT_OUT_DIR = ROOT / ".overleaf" / "data" / "appendix"
ROUND_RE = re.compile(r"round-(\d+)_results\.json$")
BENCH_NAMES = {"social_iqa": "Social IQA", "aa_omniscience": "AA-Omniscience", "gpqa": "GPQA",
               "global_mmlu_lite": "Global MMLU Lite", "lcb": "LiveCodeBench",
               "aime24": "AIME 2024", "aime25": "AIME 2025"}
BACKEND_NAMES = {"vllm": "vLLM"}


def load(folder: Path) -> dict:
    """{prompt: {(round, question): (correct, output_tokens, hit_cap)}} for one model folder."""
    out: dict = {}
    for f in sorted(folder.glob("*/round-*_results.json")):
        rnd = int(ROUND_RE.search(f.name).group(1))
        for q, r in json.loads(f.read_text())["results"].items():
            correct = r.get("correct", r.get("passed_all_tests"))
            out.setdefault(f.parent.name, {})[(rnd, q)] = (
                bool(correct), r.get("completion_tokens"), r.get("finish_reason") == "length")
    return out


def model_name(logs_dir: Path, benchmarks: list[str], a: str, b: str) -> str:
    """The checkpoint name both engines share, from the logs' config.model: the leading '-'-separated
    parts the two repo names have in common, e.g. unsloth/X-GGUF + unsloth/X-FP8 -> X."""
    def repo(folder: str) -> str:
        for bench in benchmarks:
            for f in sorted((logs_dir / bench / folder).glob("*/round-*_results.json")):
                return json.loads(f.read_text())["config"].get("model", folder).split("/")[-1]
        return folder
    ra, rb = repo(a).split("-"), repo(b).split("-")
    n = next((i for i, (x, y) in enumerate(zip(ra, rb)) if x != y), min(len(ra), len(rb)))
    return "-".join(ra[:n]) or "-".join(ra)


def stats(pairs: list, rng: np.random.Generator, resamples: int) -> dict:
    """pairs: [(question, a, b)] with a, b = (correct, output_tokens, hit_cap)."""
    qs = {q: i for i, q in enumerate(sorted({p[0] for p in pairs}))}
    qi = np.array([qs[p[0]] for p in pairs])
    ca = np.array([p[1][0] for p in pairs], dtype=float)
    cb = np.array([p[2][0] for p in pairs], dtype=float)
    diff = np.bincount(qi, weights=cb - ca, minlength=len(qs))
    count = np.bincount(qi, minlength=len(qs))
    draws = rng.integers(0, len(qs), size=(resamples, len(qs)))
    lo, hi = np.percentile(diff[draws].sum(1) / count[draws].sum(1), [2.5, 97.5]) * 100
    tok = lambda side: np.array([np.nan if p[side][1] is None else p[side][1] for p in pairs], dtype=float)  # noqa: E731
    ta, tb = np.nanmean(tok(1)), np.nanmean(tok(2))
    return {"n": len(pairs), "questions": len(qs), "acc_a": ca.mean() * 100, "acc_b": cb.mean() * 100,
            "delta": (cb - ca).mean() * 100, "lo": lo, "hi": hi, "same": (ca == cb).mean() * 100,
            "tok_a": ta, "tok_b": tb, "tok_delta": (tb / ta - 1) * 100,
            "cap_a": sum(p[1][2] for p in pairs), "cap_b": sum(p[2][2] for p in pairs)}


def compare(logs_dir: Path, a: str, b: str, benchmarks: list[str], prompt_order: list[str],
            resamples: int = 10_000, seed: int = 0) -> tuple[list[dict], list[str]]:
    """Rows (one per benchmark x prompt, then 'All prompts') and warnings about unpaired data."""
    rows, warnings = [], []
    rng = np.random.default_rng(seed)
    for bench in benchmarks:
        da, db = load(logs_dir / bench / a), load(logs_dir / bench / b)
        prompts = sorted(set(da) | set(db), key=lambda p: (prompt_order.index(p) if p in prompt_order else 99, p))
        pooled = []
        for prompt in prompts:
            ra, rb = da.get(prompt, {}), db.get(prompt, {})
            only_a, only_b = len(ra.keys() - rb.keys()), len(rb.keys() - ra.keys())
            if only_a or only_b:
                warnings.append(f"{bench}/{prompt}: {only_a} record(s) only in A, {only_b} only in B (left out)")
            pairs = [(k[1], ra[k], rb[k]) for k in sorted(ra.keys() & rb.keys())]
            if pairs:
                rows.append({"benchmark": bench, "prompt": prompt, **stats(pairs, rng, resamples)})
                pooled += pairs
        if pooled:
            rows.append({"benchmark": bench, "prompt": "All prompts", **stats(pooled, rng, resamples)})
        else:
            warnings.append(f"{bench}: no paired records")
    return rows, warnings


def markdown(rows: list[dict], label_a: str, label_b: str, per_prompt: bool = False) -> str:
    """One pooled row per benchmark; with per_prompt, every row plus mean tokens and capped rows."""
    if per_prompt:
        out = [f"| Benchmark | Prompt | n | {label_a} | {label_b} | delta acc (pts) [95% CI] | same | "
               f"tok {label_a} | tok {label_b} | delta tok | capped {label_a}/{label_b} |",
               "|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|"]
    else:
        out = [f"| Benchmark | {label_a} | {label_b} | delta acc (pts) [95% CI] | same | delta tok |",
               "|---|---:|---:|---|---:|---:|"]
    for r in rows:
        acc = (f"{r['acc_a']:.1f} | {r['acc_b']:.1f} | {r['delta']:+.1f} [{r['lo']:+.1f}, {r['hi']:+.1f}] | "
               f"{r['same']:.1f}%")
        if per_prompt:
            out.append(f"| {r['benchmark']} | {r['prompt']} | {r['n']} | {acc} | {r['tok_a']:.0f} | {r['tok_b']:.0f} | "
                       f"{r['tok_delta']:+.1f}% | {r['cap_a']}/{r['cap_b']} |")
        elif r["prompt"] == "All prompts":
            out.append(f"| {BENCH_NAMES.get(r['benchmark'], r['benchmark'])} | {acc} | {r['tok_delta']:+.1f}% |")
    return "\n".join(out)


def latex(rows: list[dict], label_a: str, label_b: str, model: str) -> str:
    a, b = esc(label_a), esc(label_b)
    out = [r"\begin{table}[ht]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
           rf"\caption{{Backend parity: {a} vs. {b} on the same model ({esc(model)}), sampling parameters, and benchmarks.}}",
           r"\label{tab:backend-parity}",
           r"\begin{tabular}{lrrlrr}", r"\toprule",
           rf"Benchmark & {a} & {b} & $\Delta$ Acc. [95\% CI] & Same Result & $\Delta$ Tokens \\", r"\midrule"]
    for r in rows:
        if r["prompt"] != "All prompts":
            continue
        out.append(f"{esc(BENCH_NAMES.get(r['benchmark'], r['benchmark']))} & {r['acc_a']:.1f} & {r['acc_b']:.1f} & "
                   f"${r['delta']:+.1f}$ [${r['lo']:+.1f}$, ${r['hi']:+.1f}$] & "
                   f"{r['same']:.1f}\\% & ${r['tok_delta']:+.1f}\\%$ \\\\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(out) + "\n"


def numbers(rows: list[dict]) -> str:
    """\\newcommand macros for the numbers the appendix text cites (pooled per benchmark, plus totals)."""
    pooled = [r for r in rows if r["prompt"] == "All prompts"]
    per_prompt = [r for r in rows if r["prompt"] != "All prompts"]
    values = {}
    for r in pooled:
        p = macro_name("Parity", r["benchmark"])
        values |= {p + "AccA": num(r["acc_a"]), p + "AccB": num(r["acc_b"]),
                   p + "Delta": num(r["delta"], signed=True),
                   p + "CILo": num(r["lo"], signed=True), p + "CIHi": num(r["hi"], signed=True),
                   p + "Same": num(r["same"]),
                   p + "TokA": num(r["tok_a"], digits=0), p + "TokB": num(r["tok_b"], digits=0),
                   p + "TokDelta": num(r["tok_delta"], signed=True),
                   p + "Questions": num(r["questions"], digits=0), p + "Pairs": num(r["n"], digits=0)}
    values |= {"ParityPairs": num(sum(r["n"] for r in pooled), digits=0),
               "ParityCappedA": num(sum(r["cap_a"] for r in pooled), digits=0),
               "ParityCappedB": num(sum(r["cap_b"] for r in pooled), digits=0),
               "ParityPromptRows": num(len(per_prompt), digits=0),
               "ParityPromptRowsCIZero": num(sum(r["lo"] <= 0 <= r["hi"] for r in per_prompt), digits=0),
               "ParityMaxPromptAbsDelta": num(max((abs(r["delta"]) for r in per_prompt), default=0))}
    return newcommands(values)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs-dir", type=Path, default=ROOT / "logs")
    ap.add_argument("--a", required=True, help="model folder of engine A (e.g. the llama.cpp run)")
    ap.add_argument("--b", required=True, help="model folder of engine B (e.g. the vLLM run)")
    ap.add_argument("--benchmarks", nargs="+", required=True)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                    help="where the paper's .tex files go (default: .overleaf/data/appendix)")
    ap.add_argument("--model-name", help="model name for the table caption (default: the part of the two "
                                         "engines' repo names they share, from the logs)")
    ap.add_argument("--per-prompt", action="store_true",
                    help="print a row per prompt, with mean tokens and capped rows")
    args = ap.parse_args()

    manifest = yaml.safe_load(args.manifest.read_text())
    meta = manifest.get("models", {})
    backend = lambda m: BACKEND_NAMES.get(meta[m]["backend"], meta[m]["backend"]) if m in meta else m  # noqa: E731
    label = lambda m: f"{backend(m)} {meta[m]['quantization']}" if m in meta else m  # noqa: E731
    rows, warnings = compare(args.logs_dir, args.a, args.b, args.benchmarks, manifest.get("prompts", []))
    for w in warnings:
        print(f"WARNING: {w}", file=sys.stderr)
    if not rows:
        print("No paired records found.", file=sys.stderr)
        return 1
    la, lb = label(args.a), label(args.b)
    print(f"{la} = {args.a}, {lb} = {args.b}; accuracy in %, delta = {lb} - {la}\n")
    print(markdown(rows, la, lb, args.per_prompt))
    src = "scripts/backend_parity.py"
    table, nums = args.out_dir / "backend_parity_table.tex", args.out_dir / "backend_parity_numbers.tex"
    ta, tb = backend(args.a), backend(args.b)   # the paper table names engines only, unless they're the same
    if ta == tb:
        ta, tb = la, lb
    model = args.model_name or model_name(args.logs_dir, args.benchmarks, args.a, args.b)
    write_tex(table, latex(rows, ta, tb, model), src)
    write_tex(nums, f"% A = {la} ({args.a}), B = {lb} ({args.b}); delta = B - A\n" + numbers(rows), src)
    print(f"\nWrote {table} and {nums}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
