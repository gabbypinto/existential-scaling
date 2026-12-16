#!/usr/bin/env python3
"""
Check data/v1/v1_clean.jsonl, the file normalize_traces.py builds. From the manifest only
benchmarks, prompts, prompt_sets and checks are used; neither verify_traces.py nor
normalize_traces.py is imported.

Hard checks (exit code 1 if any):
  duplicate_key          (a) one (model_id, benchmark, prompt_id, question_id, sample_idx) twice
  count                  (b) the (question_id, sample_idx) keys of a model x benchmark x prompt
                         are not exactly questions x samples (all 10 AIME samples); a prompt
                         missing for a model x benchmark counts as 0 rows. Each prompt set
                         (`prompts`, then each of `prompt_sets`) is counted on its own: a model x
                         benchmark with rows from a set must have all of that set's prompts.
                         Benchmarks or sets a model has no rows for at all are not flagged (runs
                         still to come).
  missing_thinking_text  thinking_text is null: re-run the cell
  missing_finish_reason  finish_reason is null: re-run the cell
Review (does not fail):
  token_sum              (c) |thinking_tokens + answer_tokens - total_output_tokens| above the
                         manifest tolerance

Usage:
  python scripts/check_v1.py
  python scripts/check_v1.py --file data/v1/v1_clean.jsonl --manifest configs/v1_manifest.yaml
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
HARD = ("duplicate_key", "count", "missing_thinking_text", "missing_finish_reason")


def check(path: Path, manifest: dict) -> tuple[int, dict, dict]:
    """Returns the row count, the cells ((model, benchmark, prompt) -> keys) and the issues
    (check -> [(cell, detail)])."""
    benches, tol = manifest["benchmarks"], manifest["checks"]
    sets = {"system": list(manifest["prompts"]), **(manifest.get("prompt_sets") or {})}   # set -> its prompts
    set_of = {p: name for name, ps in sets.items() for p in ps}
    keys = Counter()
    cells = defaultdict(set)
    issues = defaultdict(list)
    n = 0
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            n += 1
            m, b, p, q, s = (r[k] for k in ("model_id", "benchmark", "prompt_id", "question_id", "sample_idx"))
            scope = f"{b}/{m}/{p}"
            keys[(m, b, p, q, s)] += 1
            cells[(m, b, p)].add((q, s))
            for field in ("thinking_text", "finish_reason"):
                if r[field] is None:
                    issues[f"missing_{field}"].append((scope, f"{q}#{s}"))
            t, a, total = r["thinking_tokens"], r["answer_tokens"], r["total_output_tokens"]
            if None not in (t, a, total) and abs(t + a - total) > max(
                    tol["token_sum_abs_tolerance"], tol["token_sum_rel_tolerance"] * total):
                issues["token_sum"].append((scope, f"{q}#{s}: thinking {t} + answer {a} vs total {total}"))

    # (a) duplicate keys
    for (m, b, p, q, s), k in keys.items():
        if k > 1:
            issues["duplicate_key"].append((f"{b}/{m}/{p}", f"{q}#{s} appears {k} times"))

    # (b) exact counts, with missing prompts as 0 rows; each prompt set on its own. A prompt in
    # no set is listed under the set None and flagged.
    for m, b, ps in sorted({(m, b, set_of.get(p)) for m, b, p in cells}, key=lambda k: (k[0], k[1], str(k[2]))):
        spec = benches.get(b)
        prompts = sets.get(ps, [])
        for p in prompts + sorted({c[2] for c in cells if c[:2] == (m, b) and set_of.get(c[2]) == ps} - set(prompts)):
            scope = f"{b}/{m}/{p}"
            if spec is None or p not in prompts:
                issues["count"].append((scope, "benchmark or prompt not in the manifest"))
                continue
            want = {(f"{b}_{q}", s) for q in range(1, spec["questions"] + 1) for s in range(spec["samples"])}
            got = cells.get((m, b, p), set())
            if got != want:
                extra = len(got - want)
                issues["count"].append((scope, f"{len(got & want)} of {len(want)} question x sample present"
                                               + (f", {extra} unexpected" if extra else "")))
    return n, cells, issues


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", default=str(ROOT / "data" / "v1" / "v1_clean.jsonl"))
    ap.add_argument("--manifest", default=str(ROOT / "configs" / "v1_manifest.yaml"))
    args = ap.parse_args()
    manifest = yaml.safe_load(Path(args.manifest).read_text())
    n, cells, issues = check(Path(args.file), manifest)
    print(f"{args.file}: {n:,} rows, {len({c[0] for c in cells})} models, {len(cells)} model x benchmark x prompt cells")

    for check_name in HARD + ("token_sum",):
        by_cell = defaultdict(list)
        for scope, detail in issues.get(check_name, []):
            by_cell[scope].append(detail)
        review = check_name == "token_sum"
        print(f"  {check_name + (' (review)' if review else ''):<24} {len(issues.get(check_name, [])):>6}"
              + (f"  ({len(by_cell)} cells)" if by_cell else ""))
        for k, (scope, details) in enumerate(by_cell.items()):
            if review and k == 5:
                print(f"      ... {len(by_cell) - 5} more cells")
                break
            print(f"      {scope}: {details[0]}" + (f" (+{len(details) - 1} more)" if len(details) > 1 else ""))

    hard = sum(len(issues.get(c, [])) for c in HARD)
    print(f"\n{'FAIL' if hard else 'PASS'}: {hard} hard issues"
          + (" (cells with missing thinking_text / finish_reason need a re-run)" if hard else ""))
    return 1 if hard else 0


if __name__ == "__main__":
    sys.exit(main())
