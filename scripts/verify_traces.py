#!/usr/bin/env python3
"""
Check data/v1/v1_clean.jsonl (from normalize_traces.py). Exit code 1 if any hard check fails.

Hard checks (rerun_list.csv, action "rerun"):
  duplicate_key          (a) a (model_id, benchmark, prompt_id, question_id, sample_idx) key twice
  count                  (b) rows per model x benchmark x prompt != questions x samples from the
                         manifest; a prompt missing for a model x benchmark counts as 0 rows
  missing_thinking_text  thinking_text is null
  missing_finish_reason  finish_reason is null (stream dropped, or not logged and not rebuildable)
  missing_metadata       backend/quantization null: model_id not in the manifest model table
  gold_mismatch          one question_id with different gold_answer values across cells
                         (the dataset order changed between runs)
Review (listed with action "review", does not fail):
  token_sum              (c) |thinking_tokens + answer_tokens - total_output_tokens| above the
                         manifest tolerance. Usually sampled token splits that re-tokenize
                         differently (long repetition loops), not lost text.

Writes verify_report.md (with a per model x benchmark summary) and rerun_list.csv next to the input.

Usage: python scripts/verify_traces.py [--in-dir data/v1]
"""
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from normalize_traces import DEFAULT_MANIFEST, DEFAULT_OUT, load_manifest  # noqa: E402

KEY = ("model_id", "benchmark", "prompt_id", "question_id", "sample_idx")


def verify(manifest: dict, in_dir: Path) -> list[dict]:
    """Returns the issues (hard and review) and writes the report and rerun list."""
    checks = manifest["checks"]
    benches = manifest["benchmarks"]
    prompts = set(manifest["prompts"])

    issues = []
    seen = Counter()
    cell_rows = Counter()                      # (model, bench, prompt) -> rows
    cell_keys = defaultdict(set)               # (model, bench, prompt) -> {(question_id, sample_idx)}
    golds = defaultdict(lambda: defaultdict(set))
    missing = defaultdict(lambda: defaultdict(list))
    summary = defaultdict(Counter)

    def issue(check, scope, detail, action="rerun", rows=None):
        issues.append({"check": check, "action": action, "scope": scope, "detail": detail,
                       "rows": ";".join(rows or [])})

    with open(in_dir / "v1_clean.jsonl") as f:
        for line in f:
            r = json.loads(line)
            key = tuple(r[k] for k in KEY)
            seen[key] += 1
            cell = (r["model_id"], r["benchmark"], r["prompt_id"])
            cell_rows[cell] += 1
            cell_keys[cell].add((r["question_id"], r["sample_idx"]))
            row_id = f"{r['question_id']}#{r['sample_idx']}"
            if r["gold_answer"] is not None:
                golds[(r["benchmark"], r["question_id"])][str(r["gold_answer"])].add("/".join(cell))

            for field, check in (("thinking_text", "missing_thinking_text"),
                                 ("finish_reason", "missing_finish_reason")):
                if r[field] is None:
                    missing[check][cell].append(row_id)
            if r["backend"] is None or r["quantization"] is None:
                missing["missing_metadata"][cell].append(row_id)

            t, a, total = r["thinking_tokens"], r["answer_tokens"], r["total_output_tokens"]
            if None not in (t, a, total):
                tol = max(checks["token_sum_abs_tolerance"], checks["token_sum_rel_tolerance"] * total)
                if abs(t + a - total) > tol:
                    issue("token_sum", "/".join(cell), f"{row_id}: thinking {t} + answer {a} vs total {total}",
                          action="review", rows=[row_id])

            s = summary[(r["model_id"], r["benchmark"])]
            s["rows"] += 1
            s["correct"] += r["is_correct"] is True
            s["graded"] += r["is_correct"] is not None
            s["hit_token_cap"] += r["hit_token_cap"] is True
            s["no_extracted_answer"] += r["extracted_answer"] is None

    # (a) duplicate keys
    for key, n in seen.items():
        if n > 1:
            issue("duplicate_key", "/".join(map(str, key[:3])), f"{key[3]}#{key[4]} appears {n} times")

    # (b) exact counts, with missing prompts as 0 rows
    for m, b in sorted({(m, b) for m, b, _ in cell_rows}):
        for p in sorted(prompts | {p for mm, bb, p in cell_rows if (mm, bb) == (m, b)}):
            cell, spec = (m, b, p), benches.get(b)
            if spec is None or p not in prompts:
                issue("count", "/".join(cell), f"benchmark or prompt not in the manifest ({cell_rows[cell]} rows)")
                continue
            want = spec["questions"] * spec["samples"]
            got = cell_rows[cell]
            expected = {(f"{b}_{q}", s) for q in range(1, spec["questions"] + 1) for s in range(spec["samples"])}
            absent = sorted(expected - cell_keys[cell])
            if got != want or absent:
                issue("count", "/".join(cell), f"{got} rows, expected {want}"
                      + (f"; {len(absent)} question x sample missing" if absent else ""),
                      rows=[f"{q}#{s}" for q, s in absent[:50]])

    for check, by_cell in missing.items():
        for cell, rows in sorted(by_cell.items()):
            issue(check, "/".join(cell), f"{len(rows)} rows", rows=rows)

    for (b, q), values in sorted(golds.items()):
        if len(values) > 1:
            issue("gold_mismatch", f"{b}/{q}", "; ".join(f"{g!r} in {len(c)} cells (e.g. {sorted(c)[0]})"
                                                         for g, c in values.items()))

    write_report(in_dir, issues, summary)
    return issues


def write_report(in_dir: Path, issues: list[dict], summary: dict) -> None:
    hard = [i for i in issues if i["action"] == "rerun"]
    review = [i for i in issues if i["action"] == "review"]
    with open(in_dir / "rerun_list.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["check", "action", "scope", "detail", "rows"])
        w.writeheader()
        w.writerows(issues)

    L = [f"# v1 verification: {'FAIL' if hard else 'PASS'}\n",
         f"{len(hard)} hard issues, {len(review)} rows to review. Details: rerun_list.csv\n"]
    for title, items in (("Hard issues", hard), ("Review (token sum)", review)):
        L.append(f"## {title}\n")
        by = Counter(i["check"] for i in items)
        L.extend(f"- `{c}`: {n}" for c, n in sorted(by.items()))
        L.extend(f"  - `{i['scope']}`: {i['detail']}" for i in items[:60])
        L.append("" if items else "None.\n")
    L.append("## Per model x benchmark\n")
    L.append("| Model | Benchmark | Rows | Accuracy | hit_token_cap | no extracted_answer |")
    L.append("|---|---|---|---|---|---|")
    for (m, b), s in sorted(summary.items()):
        acc = f"{s['correct'] / s['graded']:.3f}" if s["graded"] else "ungraded"
        L.append(f"| {m} | {b} | {s['rows']:,} | {acc} | {s['hit_token_cap']:,} | {s['no_extracted_answer']:,} |")
    (in_dir / "verify_report.md").write_text("\n".join(L) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    ap.add_argument("--in-dir", default=str(DEFAULT_OUT))
    args = ap.parse_args()
    issues = verify(load_manifest(args.manifest), Path(args.in_dir))
    hard = [i for i in issues if i["action"] == "rerun"]
    for c, n in sorted(Counter(i["check"] for i in issues).items()):
        print(f"  {c}: {n}")
    print(f"{'FAIL' if hard else 'PASS'}: {len(hard)} hard issues; report {Path(args.in_dir) / 'verify_report.md'}")
    return 1 if hard else 0


if __name__ == "__main__":
    sys.exit(main())
