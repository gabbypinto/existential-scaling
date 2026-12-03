#!/usr/bin/env python3
"""
Build data/v1/v1_clean.jsonl from a pinned revision of the HF logs dataset: one row per
model x benchmark x prompt x question x sample, with exactly the fields in SPEC_FIELDS.

configs/v1_manifest.yaml gives the HF revision, the run_id of each dataset folder, the
model table (backend, quantization, tokenizer) and which cells are left out (excluded,
or superseded by a re-run). Raw log files are only read.

- answer_tokens: counted offline with the model's own tokenizer (thinking_tokens and
  total_output_tokens come from the log).
- finish_reason: from the log; runs that sent one 25k request without the thinking
  budget did not log it, so it is rebuilt: "length" if the whole request was used,
  else "stop".

Usage:
  python scripts/normalize_traces.py          # everything -> data/v1/v1_clean.jsonl
  python scripts/normalize_traces.py --models qwen3-8b-gguf --benchmarks gpqa
                                              # a subset -> data/v1_partial/v1_clean.jsonl
  python scripts/normalize_traces.py --snapshot-dir /path/to/local/copy
"""
import argparse
import json
import re
import sys
import time
from fnmatch import fnmatchcase
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = ROOT / "configs" / "v1_manifest.yaml"
DEFAULT_OUT = ROOT / "data" / "v1"
PARTIAL_OUT = ROOT / "data" / "v1_partial"   # filtered builds, so they never replace the full file

SPEC_FIELDS = (
    "run_id", "model_id", "backend", "quantization", "benchmark", "question_id", "sample_idx",
    "prompt_id", "thinking_text", "answer_text", "thinking_tokens", "answer_tokens",
    "total_output_tokens", "max_tokens_configured", "finish_reason", "hit_token_cap",
    "extracted_answer", "gold_answer", "is_correct", "judge_score",
)

ROUND_RE = re.compile(r"round-(\d+)_results\.json$")
QKEY_RE = re.compile(r"question_(\d+)$")


def load_manifest(path) -> dict:
    return yaml.safe_load(Path(path).read_text())


def download_snapshot(manifest: dict) -> Path:
    from huggingface_hub import snapshot_download
    hf = manifest["hf"]
    return Path(snapshot_download(hf["repo"], repo_type=hf["repo_type"], revision=hf["revision"],
                                  allow_patterns=["*.json"], max_workers=16))


# ----------------------------------------------------------------------------- which cells

def find_cells(root: Path, manifest: dict) -> list[dict]:
    """Every <prefix><benchmark>/<model_id>/<prompt>/ folder with round files. The first
    manifest source whose prefix (and optional `models` globs) matches gives the run_id."""
    aliases = manifest.get("prompt_aliases", {})
    by_dir: dict[Path, list[Path]] = {}
    for f in root.rglob("round-*_results.json"):
        by_dir.setdefault(f.parent, []).append(f)
    cells = []
    for d, files in sorted(by_dir.items()):
        rel = d.relative_to(root).as_posix() + "/"
        for src in manifest["sources"]:
            parts = rel[len(src["prefix"]):].strip("/").split("/")
            if rel.startswith(src["prefix"]) and (
                    not src.get("models") or (len(parts) > 1 and any(fnmatchcase(parts[1], g) for g in src["models"]))):
                break
        else:
            continue
        if src.get("skip") or len(parts) != 3:
            continue
        benchmark, model_id, prompt_dir = parts
        prompt_id = aliases.get(prompt_dir, prompt_dir)
        cells.append({
            "cell_id": f"{src['run_id']}/{benchmark}/{model_id}/{prompt_id}",
            "run_id": src["run_id"], "benchmark": benchmark, "model_id": model_id, "prompt_id": prompt_id,
            "files": sorted(files, key=lambda p: int(ROUND_RE.search(p.name).group(1))),
        })
    return cells


def left_out(cells: list[dict], manifest: dict) -> dict[str, str]:
    """cell_id -> reason, for cells not written to v1_clean.jsonl.

    exclude_cells: `cell` is a glob over cell ids.
    supersede: once `run_id` has a cell in a (base model, benchmark, prompt) slot, the
    cells of the `replaces` runs in that slot are left out.
    """
    base = lambda c: manifest["models"].get(c["model_id"], {}).get("base_model")  # noqa: E731
    out = {}
    for c in cells:
        for e in manifest.get("exclude_cells") or []:
            if fnmatchcase(c["cell_id"], e["cell"]):
                out[c["cell_id"]] = e.get("reason") or "excluded"
    for rule in manifest.get("supersede") or []:
        new = {(base(c), c["benchmark"], c["prompt_id"]) for c in cells if c["run_id"] == rule["run_id"]}
        for c in cells:
            if (c["cell_id"] not in out and c["run_id"] in rule["replaces"]
                    and c["benchmark"] in rule.get("benchmarks", [c["benchmark"]])
                    and (base(c), c["benchmark"], c["prompt_id"]) in new):
                out[c["cell_id"]] = f"superseded by {rule['run_id']}"
    return out


# ----------------------------------------------------------------------------- rows

class TokenCounter:
    """Offline token counts with each model's HF tokenizer (no special tokens added)."""

    def __init__(self):
        self._tok = {}

    def count(self, repo: str | None, texts: list) -> list:
        if repo is None:
            return [None] * len(texts)
        if repo not in self._tok:
            from huggingface_hub import hf_hub_download
            from tokenizers import Tokenizer
            tok = Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json"))
            tok.no_truncation()
            tok.no_padding()
            self._tok[repo] = tok
        out = [None if t is None else 0 for t in texts]
        idx = [i for i, t in enumerate(texts) if t]
        for i, enc in zip(idx, self._tok[repo].encode_batch([texts[i] for i in idx], add_special_tokens=False)):
            out[i] = len(enc.ids)
        return out


def to_row(cell: dict, model: dict, judged: bool, cfg: dict, sample_idx: int, qkey: str, rec: dict) -> dict:
    benchmark = cell["benchmark"]
    budget = cfg.get("thinking_budget") or 0
    max_out = cfg.get("max_output_tokens") or 0
    # what eval_base.query() requests in total, with or without thinking
    max_tokens = min(budget + max_out, cfg.get("context_window") or 32768)
    total = rec.get("completion_tokens")

    finish = rec.get("finish_reason")
    if finish is None and not cfg.get("enforce_thinking_budget") and total is not None:
        finish = "length" if total >= max_tokens else "stop"

    if judged:   # LLM-judged (BullshitBench): score 0/1/2, null until graded
        judge_score = rec.get("score")
        is_correct = None if judge_score is None else judge_score == 2
    else:
        judge_score = None
        c = rec.get("correct", rec.get("passed_all_tests"))
        is_correct = None if c is None else bool(c)

    gold = rec.get("correct_answer")
    if gold is not None and benchmark.startswith("aime"):
        try:
            gold = str(int(gold))   # "025" and 25 are the same AIME answer
        except (TypeError, ValueError):
            gold = str(gold)

    return {
        "run_id": cell["run_id"],
        "model_id": cell["model_id"],
        "backend": model.get("backend"),
        "quantization": model.get("quantization"),
        "benchmark": benchmark,
        "question_id": f"{benchmark}_{int(QKEY_RE.search(qkey).group(1))}",
        "sample_idx": sample_idx,
        "prompt_id": cell["prompt_id"],
        "thinking_text": rec.get("thinking"),
        "answer_text": rec.get("raw_answer"),
        "thinking_tokens": rec.get("thinking_tokens"),
        "answer_tokens": None,   # counted per cell in build()
        "total_output_tokens": total,
        "max_tokens_configured": max_tokens,
        "finish_reason": finish,
        "hit_token_cap": None if finish is None else finish == "length",
        "extracted_answer": (rec.get("extracted_code") or None) if "extracted_code" in rec else rec.get("extracted_answer"),
        "gold_answer": gold,
        "is_correct": is_correct,
        "judge_score": judge_score,
    }


def build(manifest: dict, root: Path, out_dir: Path, counter,
          benchmarks: list | None = None, models: list | None = None) -> dict:
    """Write v1_clean.jsonl. benchmarks / models (model_id globs) limit it to a subset."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cells = find_cells(root, manifest)
    dropped = left_out(cells, manifest)   # on all cells, so a re-run still replaces its old cells
    cells = [c for c in cells if c["cell_id"] not in dropped
             and (not benchmarks or c["benchmark"] in benchmarks)
             and (not models or any(fnmatchcase(c["model_id"], m) for m in models))]
    print(f"snapshot {root}: {len(cells)} cells ({len(dropped)} left out)")

    tmp = out_dir / "v1_clean.jsonl.tmp"
    n_rows, t0 = 0, time.time()
    with open(tmp, "w") as f:
        for i, cell in enumerate(cells, 1):
            model = manifest["models"].get(cell["model_id"], {})
            judged = manifest["benchmarks"].get(cell["benchmark"], {}).get("judged", False)
            rows = []
            for path in cell["files"]:
                data = json.loads(path.read_text())
                sample_idx = int(ROUND_RE.search(path.name).group(1)) - 1
                for qkey, rec in data.get("results", {}).items():
                    rows.append(to_row(cell, model, judged, data.get("config", {}), sample_idx, qkey, rec))
            rows.sort(key=lambda r: (r["sample_idx"], int(r["question_id"].rsplit("_", 1)[1])))
            for r, n in zip(rows, counter.count(model.get("tokenizer"), [r["answer_text"] for r in rows])):
                r["answer_tokens"] = n
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n_rows += len(rows)
            if i % 50 == 0 or i == len(cells):
                print(f"  [{i}/{len(cells)}] {n_rows} rows, {time.time() - t0:.0f}s")
    tmp.replace(out_dir / "v1_clean.jsonl")

    info = {"hf_repo": manifest["hf"]["repo"], "hf_revision": manifest["hf"]["revision"],
            "built_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "benchmarks": benchmarks, "models": models,
            "n_cells": len(cells), "n_rows": n_rows,
            "left_out": [{"cell_id": k, "reason": v} for k, v in sorted(dropped.items())]}
    (out_dir / "v1_build_info.json").write_text(json.dumps(info, indent=2))
    print(f"wrote {out_dir / 'v1_clean.jsonl'} ({n_rows} rows) in {time.time() - t0:.0f}s")
    return info


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    ap.add_argument("--snapshot-dir", help="local copy of the dataset (default: download the pinned revision)")
    ap.add_argument("--benchmarks", nargs="*", help="only these benchmarks")
    ap.add_argument("--models", nargs="*", help="only these model_ids (globs ok, e.g. 'qwen3-8b*')")
    ap.add_argument("--out-dir", help=f"default {DEFAULT_OUT.relative_to(ROOT)}, "
                                      f"or {PARTIAL_OUT.relative_to(ROOT)} with --benchmarks/--models")
    args = ap.parse_args()
    out_dir = Path(args.out_dir) if args.out_dir else (PARTIAL_OUT if args.benchmarks or args.models else DEFAULT_OUT)
    manifest = load_manifest(args.manifest)
    root = Path(args.snapshot_dir) if args.snapshot_dir else download_snapshot(manifest)
    build(manifest, root, out_dir, TokenCounter(), benchmarks=args.benchmarks, models=args.models)
    return 0


if __name__ == "__main__":
    sys.exit(main())
