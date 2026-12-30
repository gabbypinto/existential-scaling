#!/usr/bin/env python3
"""
Grade stored eval logs again with the current graders (src/benchmarks/), from each row's
raw_answer. Since 2026-12-22 the graders take the LAST answer (last \\boxed{}, last code block,
last "Answer: X"; AA-Omniscience: the text after the model's own last </think>), because a model
can keep reasoning after a budget-forced </think> and the first match then comes from that
reasoning. GPQA already took the last letter; BullshitBench is judged and left alone.

Reads a local copy of the logs (same layout as HF: <benchmark>/<model>/[<set>/]<prompt>/ at the
top level and under legacy/logs_new/; _smoke/ and legacy/logs/ are skipped). Only round files
whose grades change are rewritten (same JSON format), plus the summary.json of their folder
(per-question pass fields and overall accuracy). The changed paths go to
<logs-dir>/regrade_changed.txt for upload_logs.py --files-from. Prints old -> new correct rows
per folder that changes.

LCB: the tests are run again only for rows whose extracted code changed. That runs model-written
programs, so it happens only with --lcb-tests, inside the eval container; without it LCB folders
are only counted.

Usage:
  python scripts/regrade_logs.py --logs-dir logs/_regrade --dry-run          # report, write nothing
  python scripts/regrade_logs.py --logs-dir logs/_regrade --benchmarks aime24,aime25
  python ../scripts/regrade_logs.py --logs-dir logs/_regrade --benchmarks lcb --lcb-tests   # eval container
  python src/upload_logs.py --root logs/_regrade --files-from logs/_regrade/regrade_changed.txt -m "regrade: last answer"
"""
import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from benchmarks import REGISTRY  # noqa: E402
from eval_base import accuracy_metrics, is_correct, question_pass_fields  # noqa: E402

ROUND_RE = re.compile(r"round-(\d+)_results\.json$")
QKEY_RE = re.compile(r"question_(\d+)$")
SKIP = [("_smoke",), ("legacy", "logs")]   # not study data (see verify_traces.py)
LEGACY = ("legacy", "logs_new")           # phase-1 logs; v1 reads some of them


def find_cells(root: Path, benchmarks: list | None) -> dict[Path, tuple[str, list[Path]]]:
    """prompt folder -> (benchmark, its round files)."""
    cells: dict[Path, tuple[str, list[Path]]] = {}
    for f in sorted(root.rglob("round-*_results.json")):
        parts = f.parent.relative_to(root).parts
        if any(parts[:len(x)] == x for x in SKIP):
            continue
        bench = parts[2] if parts[:2] == LEGACY else parts[0]
        if (benchmarks and bench not in benchmarks) or bench not in REGISTRY:
            continue
        cells.setdefault(f.parent, (bench, []))[1].append(f)
    return cells


def update_summary(folder: Path, datas: dict[Path, dict]) -> bool:
    """Per-question pass fields and overall accuracy in summary.json from the (regraded) rounds."""
    path = folder / "summary.json"
    if not path.exists():
        return False
    summary = json.loads(path.read_text())
    per_q = summary.get("per_question") or {}
    passing: dict[str, list[int]] = {q: [] for q in per_q}
    for f, data in datas.items():
        rnd = int(ROUND_RE.search(f.name).group(1))
        for qkey, rec in data["results"].items():
            if is_correct(rec):
                passing.setdefault(qkey, []).append(rnd)
    for qkey, entry in per_q.items():
        entry.update(question_pass_fields(sorted(passing[qkey]), entry.get("num_rounds") or len(datas)))
    summary.update(accuracy_metrics(per_q))
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return True


def regrade(root: Path, benchmarks: list | None, dry_run: bool, lcb_tests: bool, workers: int) -> list[str]:
    cells = find_cells(root, benchmarks)
    print(f"{root}: {len(cells)} prompt folders")
    problems: dict[str, list] = {}
    changed_files: list[str] = []
    total = {"rows": 0, "changed": 0, "flips": 0, "lcb_pending": 0}

    for folder, (bench_name, files) in cells.items():
        bench = REGISTRY[bench_name]()
        datas = {f: json.loads(f.read_text()) for f in files}

        if bench.needs_problems and not lcb_tests:
            from benchmarks.lcb import extract_code
            recs = [rec for data in datas.values() for rec in data["results"].values()]
            n = sum(extract_code(rec.get("raw_answer") or "") != rec.get("extracted_code") for rec in recs)
            if n:
                print(f"  {folder.relative_to(root)}: {n} rows with other code, not re-tested (no --lcb-tests)")
            total["rows"] += len(recs)
            total["lcb_pending"] += n
            continue

        if bench.needs_problems and bench_name not in problems:
            cfg = yaml.safe_load((ROOT / "configs" / "benchmarks" / f"{bench_name}.yaml").read_text())
            problems[bench_name] = bench.load_problems(cfg)
        rows = problems.get(bench_name)

        jobs = []   # (round file, qkey, rec, problem row)
        for f, data in datas.items():
            for qkey, rec in data["results"].items():
                row = None
                if rows is not None:
                    row = rows[int(QKEY_RE.search(qkey).group(1)) - 1]
                    if row.get("question_title") != rec.get("question_title"):
                        raise SystemExit(f"{folder}/{f.name} {qkey}: dataset row does not match the log "
                                         f"({row.get('question_title')!r} vs {rec.get('question_title')!r})")
                jobs.append((f, qkey, rec, row))
        total["rows"] += len(jobs)

        with ThreadPoolExecutor(max_workers=workers if bench.needs_problems else 1) as pool:
            updates = list(pool.map(lambda j: bench.regrade(j[2], j[3]), jobs))

        before = sum(is_correct(rec) for _, _, rec, _ in jobs)
        touched = set()
        for (f, _, rec, _), upd in zip(jobs, updates):
            diff = {k: v for k, v in upd.items() if rec.get(k) != v}
            if diff:
                total["changed"] += 1
                total["flips"] += is_correct(rec) != is_correct({**rec, **diff})
                rec.update(diff)
                touched.add(f)
        after = sum(is_correct(rec) for _, _, rec, _ in jobs)
        if not touched:
            continue
        print(f"  {folder.relative_to(root)}: correct {before} -> {after} of {len(jobs)} rows")
        if dry_run:
            continue
        for f in sorted(touched):
            f.write_text(json.dumps(datas[f], indent=2, ensure_ascii=False))
            changed_files.append(f.relative_to(root).as_posix())
        if update_summary(folder, datas):
            changed_files.append((folder / "summary.json").relative_to(root).as_posix())

    print(f"\n{total['rows']:,} rows checked, {total['changed']:,} with new grading fields, "
          f"{total['flips']:,} grade flips" + (f", {total['lcb_pending']:,} LCB rows not re-tested" if total["lcb_pending"] else ""))
    if dry_run:
        print("Dry run: nothing written.")
    else:
        out = root / "regrade_changed.txt"
        out.write_text("".join(p + "\n" for p in changed_files))
        print(f"{len(changed_files)} files rewritten; list: {out}")
    return changed_files


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs-dir", required=True, type=Path, help="local copy of the logs (never the HF cache)")
    ap.add_argument("--benchmarks", default="", help="comma-separated (default: all)")
    ap.add_argument("--dry-run", action="store_true", help="report the changes, write nothing")
    ap.add_argument("--lcb-tests", action="store_true", help="re-run LCB tests for rows whose code changed "
                                                             "(runs model code: eval container only)")
    ap.add_argument("--workers", type=int, default=8, help="LCB rows re-tested at once")
    args = ap.parse_args()
    if not args.dry_run and "huggingface/hub" in args.logs_dir.resolve().as_posix():
        ap.error("--logs-dir points into the HF cache, which must not be edited; download a copy "
                 "with local_dir (a --dry-run may read the cache)")
    benchmarks = [b for b in args.benchmarks.split(",") if b] or None
    regrade(args.logs_dir, benchmarks, args.dry_run, args.lcb_tests, args.workers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
