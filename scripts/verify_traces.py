#!/usr/bin/env python3
"""
Check the raw eval logs: the HF logs dataset (default: its latest revision) or a local logs
folder with the same layout. Run this first; normalize_traces.py builds data/v1/v1_clean.jsonl
afterwards from the same revision (paper_pipeline.sh runs both on one sha).

Every folder with round-N_results.json files is checked. Skipped: _smoke/ (smoke tests),
legacy/logs/ (pre-study archive in an older layout with no prompt folders and other benchmark
names; not used by the analysis) and, unless --include-legacy is given, legacy/logs_new/ (the
phase-1 logs; the cells v1 keeps from them were copied to the top level). A folder is
<location><benchmark>/<model>/<prompt>/ (the system prompts, manifest `prompts`) or
<location><benchmark>/<model>/<set>/<prompt>/ (a set in the manifest's `prompt_sets`), where
location is "" or e.g. "legacy/logs_new/"; each location is checked on its own and issues show
the full path. From the manifest only benchmarks, prompts, prompt_sets, prompt_aliases, models
and checks are used.

The point: every question of every run has its full raw trace stored, so later analysis can
work from the saved logs without re-running inference. "Stored" means present in the log
file itself (normalize_traces.py can still rebuild a missing finish_reason for v1).

Hard checks (rerun_list.csv, action "rerun"; exit code 1 if any):
  unreadable_file        a round file that is not valid JSON or has no "results" (its rows then
                         also show as missing under count)
  duplicate_key          (a) one (location, model, benchmark, prompt, question, round) twice,
                         e.g. a Predicted folder next to Predicted_Optimal
  count                  (b) rows per location x model x benchmark x prompt != questions x
                         samples, i.e. every question with every sample (all 10 AIME rounds);
                         a prompt missing for a model x benchmark counts as 0 rows. Each prompt
                         set is counted on its own: a model x benchmark with any folder of a set
                         must have all of that set's prompts
  missing_thinking_text  thinking (the <think> text) is null
  missing_answer_text    raw_answer (the final answer text) is null; "" is a valid empty answer
  missing_token_counts   thinking_tokens or completion_tokens is null
  missing_finish_reason  finish_reason is null: a dropped stream (a few rows), or a run that never
                         logged it (all rows of the folder; the no-budget phase-1 runs)
  missing_metadata       model folder not in the manifest's models table (no backend/quantization)
  undecoded_text         thinking or raw_answer saved as raw byte-level tokenizer pieces (Ġ for a
                         space, Ċ for a newline) instead of text: at least 3 such markers and more
                         of them than real spaces and newlines. The server's tokenizer was broken
                         (e.g. DeepSeek-R1-Distill-Llama on the Spark's vLLM 0.31), so the prompt
                         was likely mis-encoded too; re-run
  gold_mismatch          one question with different correct_answer values across folders
                         (the dataset order changed between runs)
Review (action "review", does not fail):
  token_sum              (c) |thinking_tokens + answer tokens - completion_tokens| above the
                         manifest tolerance; answer tokens = raw_answer counted with the model's
                         tokenizer. thinking_tokens is the stored thinking text re-tokenized and
                         completion_tokens comes from the server, so a large gap would mean lost
                         text; usually it is token splits that re-tokenize differently (long
                         repetition loops).
  think_tag_in_answer    the answer text contains <think> or </think>: the model kept reasoning
                         after the thinking budget closed its thinking, then closed it itself.
                         Nothing is lost, but the answer text holds extra reasoning.

Prints a short summary (one line per model, hard issues with a few examples, then PASS/FAIL) and
writes the full verify_report.md (with a per model x benchmark table) and rerun_list.csv to --out-dir.

Usage:
  python scripts/verify_traces.py                                  # latest HF revision, all but legacy
  python scripts/verify_traces.py --include-legacy                 # also legacy/logs_new/
  python scripts/verify_traces.py --models 'gemma-*' --benchmarks gpqa aime25
  python scripts/verify_traces.py --models 'qwen3.5-4b-*' --prompt-set controls paraphrase
  python scripts/verify_traces.py --revision <sha>
  python scripts/verify_traces.py --logs-dir logs --models qwen3.5-9b-fp8-dynamic-v100
"""
import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from fnmatch import fnmatchcase
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = ROOT / "configs" / "v1_manifest.yaml"
DEFAULT_OUT = ROOT / "data" / "verify"

ROUND_RE = re.compile(r"round-(\d+)_results\.json$")
QKEY_RE = re.compile(r"question_(\d+)$")
SKIP = [("_smoke",), ("legacy", "logs")]   # path prefixes not checked (see the docstring)
LEGACY = ("legacy", "logs_new")            # checked only with --include-legacy
SYSTEM = "system"                          # the prompt set in the manifest's `prompts` (no set folder)


def undecoded(text: str) -> bool:
    """Text made of raw byte-level BPE pieces (Ġ = space, Ċ = newline) rather than decoded text."""
    markers = text.count("Ġ") + text.count("Ċ")
    return markers >= 3 and markers > text.count(" ") + text.count("\n")


def download(manifest: dict, revision: str, models: list | None, benchmarks: list | None,
             include_legacy: bool = False) -> tuple[Path, str]:
    """The *.json files of one HF revision (only the matching folders when filtered) -> (path, sha)."""
    from huggingface_hub import HfApi, snapshot_download
    hf = manifest["hf"]
    sha = HfApi().repo_info(hf["repo"], repo_type=hf["repo_type"], revision=revision).sha
    patterns = [f"*{b}/{m}/*.json" for b in benchmarks or ["*"] for m in models or ["*"]]
    path = snapshot_download(hf["repo"], repo_type=hf["repo_type"], revision=sha, allow_patterns=patterns,
                             ignore_patterns=None if include_legacy else ["/".join(LEGACY) + "/*"],
                             max_workers=16)
    return Path(path), sha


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


def scope_of(loc: str, benchmark: str, model: str, prompt_set: str, prompt: str) -> str:
    """The folder path: <loc><benchmark>/<model>/[<set>/]<prompt> (no set folder for the system set)."""
    return f"{loc}{benchmark}/{model}/" + ("" if prompt_set == SYSTEM else f"{prompt_set}/") + prompt


def find_folders(root: Path, aliases: dict, models: list | None, benchmarks: list | None,
                 include_legacy: bool = False, sets: set | frozenset = frozenset(),
                 prompt_sets: list | None = None) -> list[dict]:
    """Every <location><benchmark>/<model>/[<set>/]<prompt>/ folder with round files, except SKIP
    (and LEGACY unless include_legacy). <set> is one of `sets` (the manifest's prompt_sets);
    without it the folder belongs to the system set. prompt_sets keeps only those sets."""
    skip = SKIP if include_legacy else SKIP + [LEGACY]
    by_dir: dict[Path, list[Path]] = {}
    for f in root.rglob("round-*_results.json"):
        by_dir.setdefault(f.parent, []).append(f)
    folders = []
    for d, files in sorted(by_dir.items()):
        parts = d.relative_to(root).parts
        if len(parts) < 3 or any(parts[:len(x)] == x for x in skip):
            continue
        if len(parts) >= 4 and parts[-2] in sets:
            *loc, benchmark, model, prompt_set, prompt = parts
        else:
            *loc, benchmark, model, prompt = parts
            prompt_set = SYSTEM
        if (benchmarks and benchmark not in benchmarks) or (models and not any(fnmatchcase(model, m) for m in models)) \
                or (prompt_sets and prompt_set not in prompt_sets):
            continue
        folders.append({"location": "".join(p + "/" for p in loc), "benchmark": benchmark, "model": model,
                        "set": prompt_set, "prompt": aliases.get(prompt, prompt),
                        "files": sorted(files, key=lambda p: int(ROUND_RE.search(p.name).group(1)))})
    return folders


REVIEW_CHECKS = {"token_sum", "think_tag_in_answer"}


def verify(manifest: dict, root: Path, out_dir: Path, counter, models: list | None = None,
           benchmarks: list | None = None, source: str | None = None,
           include_legacy: bool = False, prompt_sets: list | None = None) -> tuple[list[dict], dict]:
    """Returns the issues (hard and review) and the per model x benchmark summary, and writes
    the report and rerun list."""
    checks = manifest["checks"]
    benches = manifest["benchmarks"]
    sets = {SYSTEM: list(manifest["prompts"]), **(manifest.get("prompt_sets") or {})}   # set -> its prompts
    known = manifest["models"]
    folders = find_folders(root, manifest.get("prompt_aliases", {}), models, benchmarks, include_legacy,
                           set(sets) - {SYSTEM}, prompt_sets)
    print(f"Checking {source or root}: {len(folders)} prompt folders")

    issues = []
    seen = Counter()
    cell_rows = Counter()                      # (location, benchmark, model, set, prompt) -> rows
    cell_keys = defaultdict(set)               # same -> {(question_id, sample_idx)}
    golds = defaultdict(lambda: defaultdict(set))
    missing = defaultdict(lambda: defaultdict(list))   # check -> (location, model, scope) -> row ids
    scope_rows = Counter()                     # prompt folder -> rows
    summary = defaultdict(Counter)

    def issue(check, scope, detail, action="rerun", rows=None, model=None):   # model = (location, model)
        issues.append({"check": check, "action": action, "scope": scope, "detail": detail,
                       "rows": ";".join(rows or []), "model": model})

    if not folders:
        issue("count", "-", "no log folders found (check --models / --benchmarks / --prompt-set)")

    for fd in folders:
        loc, b, m, ps, p = fd["location"], fd["benchmark"], fd["model"], fd["set"], fd["prompt"]
        cell = (loc, b, m, ps, p)
        scope = scope_of(*cell)
        judged = benches.get(b, {}).get("judged", False)
        entry = known.get(m) or {}
        if entry.get("backend") is None or entry.get("quantization") is None:
            issue("missing_metadata", scope, f"{m} is not in the manifest's models table", model=(loc, m))

        recs = []
        for path in fd["files"]:
            try:
                data = json.loads(path.read_text())
                results = data["results"]
                if not isinstance(results, dict):
                    raise ValueError("results is not a dict")
            except (ValueError, KeyError, TypeError, UnicodeDecodeError) as e:
                issue("unreadable_file", f"{scope}/{path.name}", f"{type(e).__name__}: {e}"[:200], model=(loc, m))
                continue
            sample_idx = int(ROUND_RE.search(path.name).group(1)) - 1
            for qkey, rec in results.items():
                recs.append((f"{b}_{int(QKEY_RE.search(qkey).group(1))}", sample_idx, rec))
        answer_tokens = counter.count(entry.get("tokenizer"), [rec.get("raw_answer") for *_, rec in recs])

        for (qid, s, rec), a in zip(recs, answer_tokens):
            row_id = f"{qid}#{s}"
            seen[cell + (qid, s)] += 1
            cell_rows[cell] += 1
            cell_keys[cell].add((qid, s))
            scope_rows[scope] += 1

            gold = rec.get("correct_answer")
            if gold is not None:
                if b.startswith("aime"):
                    try:
                        gold = str(int(gold))   # "025" and 25 are the same AIME answer
                    except (TypeError, ValueError):
                        pass
                golds[(b, qid)][str(gold)].add(scope)

            answer, finish = rec.get("raw_answer"), rec.get("finish_reason")
            t, total = rec.get("thinking_tokens"), rec.get("completion_tokens")
            for check, bad in (("missing_thinking_text", rec.get("thinking") is None),
                               ("missing_answer_text", answer is None),
                               ("missing_token_counts", t is None or total is None),
                               ("missing_finish_reason", finish is None),
                               ("undecoded_text", undecoded(rec.get("thinking") or "") or undecoded(answer or "")),
                               ("think_tag_in_answer", bool(answer) and ("<think>" in answer or "</think>" in answer))):
                if bad:
                    missing[check][(loc, m, scope)].append(row_id)

            if None not in (t, a, total):
                tol = max(checks["token_sum_abs_tolerance"], checks["token_sum_rel_tolerance"] * total)
                if abs(t + a - total) > tol:
                    issue("token_sum", scope, f"{row_id}: thinking {t} + answer {a} vs total {total}",
                          action="review", rows=[row_id], model=(loc, m))

            if judged:   # LLM-judged (BullshitBench): score 0/1/2, null until graded
                correct = None if rec.get("score") is None else rec["score"] == 2
            else:
                correct = rec.get("correct", rec.get("passed_all_tests"))
            extracted = (rec.get("extracted_code") or None) if "extracted_code" in rec else rec.get("extracted_answer")
            sm = summary[(loc, m, b, ps)]
            sm["rows"] += 1
            sm["correct"] += bool(correct)
            sm["graded"] += correct is not None
            sm["hit_token_cap"] += finish == "length"
            sm["no_extracted_answer"] += extracted is None

    # (a) duplicate keys
    for key, n in seen.items():
        if n > 1:
            *cell, qid, s = key
            issue("duplicate_key", scope_of(*cell), f"{qid}#{s} appears {n} times", model=(cell[0], cell[2]))

    # (b) exact counts, with missing prompts as 0 rows; each prompt set on its own
    for loc, b, m, ps in sorted({c[:4] for c in cell_rows}):
        prompts = set(sets[ps])
        for p in sorted(prompts | {c[4] for c in cell_rows if c[:4] == (loc, b, m, ps)}):
            cell, spec = (loc, b, m, ps, p), benches.get(b)
            scope = scope_of(*cell)
            if spec is None or p not in prompts:
                issue("count", scope, f"benchmark or prompt not in the manifest ({cell_rows[cell]} rows)",
                      model=(loc, m))
                continue
            want = spec["questions"] * spec["samples"]
            got = cell_rows[cell]
            expected = {(f"{b}_{q}", s) for q in range(1, spec["questions"] + 1) for s in range(spec["samples"])}
            absent = sorted(expected - cell_keys[cell])
            if got != want or absent:
                issue("count", scope, f"{got} rows, expected {want}"
                      + (f"; {len(absent)} question x sample missing" if absent else ""),
                      rows=[f"{q}#{s}" for q, s in absent[:50]], model=(loc, m))

    for check, by_scope in sorted(missing.items()):
        for (loc, m, scope), rows in sorted(by_scope.items()):
            issue(check, scope, f"{len(rows)} of {scope_rows[scope]} rows", rows=rows, model=(loc, m),
                  action="review" if check in REVIEW_CHECKS else "rerun")

    for (b, q), values in sorted(golds.items()):
        if len(values) > 1:
            issue("gold_mismatch", f"{b}/{q}", "; ".join(f"{g!r} in {len(c)} folders (e.g. {sorted(c)[0]})"
                                                         for g, c in values.items()))

    write_report(out_dir, issues, summary, source or str(root))
    return issues, summary


def write_report(out_dir: Path, issues: list[dict], summary: dict, source: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    hard = [i for i in issues if i["action"] == "rerun"]
    review = [i for i in issues if i["action"] == "review"]
    with open(out_dir / "rerun_list.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["check", "action", "scope", "detail", "rows"], extrasaction="ignore")
        w.writeheader()
        w.writerows(issues)

    L = [f"# Log verification: {'FAIL' if hard else 'PASS'}\n",
         f"Logs: {source}\n",
         f"{len(hard)} hard issues, {len(review)} rows to review. Details: rerun_list.csv\n"]
    for title, items in (("Hard issues", hard), ("Review (not a failure)", review)):
        L.append(f"## {title}\n")
        by = Counter(i["check"] for i in items)
        L.extend(f"- `{c}`: {n}" for c, n in sorted(by.items()))
        L.extend(f"  - `{i['scope']}`: {i['detail']}" for i in items[:60])
        L.append("" if items else "None.\n")
    L.append("## Per model x benchmark\n")
    L.append("| Location | Model | Benchmark | Prompt set | Rows | Accuracy | hit_token_cap | no extracted_answer |")
    L.append("|---|---|---|---|---|---|---|---|")
    for (loc, m, b, ps), s in sorted(summary.items(), key=lambda kv: (kv[0][1], kv[0][0], kv[0][2], kv[0][3] != SYSTEM, kv[0][3])):
        acc = f"{s['correct'] / s['graded']:.3f}" if s["graded"] else "ungraded"
        L.append(f"| {loc or '(top)'} | {m} | {b} | {ps} | {s['rows']:,} | {acc} | {s['hit_token_cap']:,} | "
                 f"{s['no_extracted_answer']:,} |")
    (out_dir / "verify_report.md").write_text("\n".join(L) + "\n")


def print_summary(issues: list[dict], summary: dict, report: Path, examples: int = 3) -> None:
    """Short terminal summary: one line per model, hard issues with a few examples, PASS/FAIL."""
    hard = [i for i in issues if i["action"] == "rerun"]
    review = [i for i in issues if i["action"] == "review"]
    per_model = defaultdict(lambda: {"benchmarks": set(), "rows": 0, "cap": 0, "issues": 0})
    for (loc, m, b, _), s in summary.items():
        e = per_model[(loc, m)]
        e["benchmarks"].add(b)
        e["rows"] += s["rows"]
        e["cap"] += s["hit_token_cap"]
    for i in hard:
        if i["model"]:
            per_model[i["model"]]["issues"] += 1

    if per_model:
        names = {k: f"{k[0]}{k[1]}" for k in per_model}
        w = max(len("model"), *map(len, names.values()))
        print(f"\n  {'model':<{w}}  benchmarks        rows   hit cap  hard issues")
        for k in sorted(per_model, key=lambda k: (k[1], k[0])):
            e = per_model[k]
            print(f"  {names[k]:<{w}}  {len(e['benchmarks']):>10}  {e['rows']:>10,}  {e['cap']:>8,}  "
                  f"{e['issues'] or '-'}")
        rows = sum(e["rows"] for e in per_model.values())
        benches = {b for e in per_model.values() for b in e["benchmarks"]}
        print(f"  {len(per_model)} models, {len(benches)} benchmarks, {rows:,} rows")

    if hard:
        print("\nHard issues:")
        by = defaultdict(list)
        for i in hard:
            by[i["check"]].append(i)
        w = max(map(len, by))
        for check, items in sorted(by.items()):
            for n, i in enumerate(items[:examples]):
                head = f"{check:<{w}}  {len(items):>5}" if n == 0 else " " * (w + 7)
                print(f"  {head}  {i['scope']}: {i['detail']}")
            if len(items) > examples:
                print(f"  {' ' * (w + 7)}  ... {len(items) - examples} more in the report")
    if review:
        rows = Counter()
        for i in review:
            rows[i["check"]] += len(i["rows"].split(";"))
        print("\nReview (not a failure; listed in the report): "
              + ", ".join(f"{c} {n:,} rows" for c, n in sorted(rows.items())))

    if report.is_absolute() and report.is_relative_to(Path.cwd()):
        report = report.relative_to(Path.cwd())
    print(f"\n{'FAIL' if hard else 'PASS'}: {len(hard)} hard issues. Report: {report}"
          + (" (rows to re-run: rerun_list.csv next to it)" if hard else ""))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    ap.add_argument("--logs-dir", help="check a local logs folder (same layout) instead of the HF dataset")
    ap.add_argument("--revision", default="main", help="HF revision to check (default: the latest)")
    ap.add_argument("--models", nargs="*", help="model folder names, globs ok (e.g. 'gemma-*')")
    ap.add_argument("--benchmarks", nargs="*", help="only these benchmarks")
    ap.add_argument("--prompt-set", nargs="*", help="only these prompt sets: system or a manifest prompt_sets key "
                                                    "(default: all)")
    ap.add_argument("--include-legacy", action="store_true",
                    help="also check legacy/logs_new/ (the phase-1 logs; skipped by default)")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    args = ap.parse_args()
    split = lambda xs: [x for a in xs for x in a.split(",") if x] if xs else None  # noqa: E731  (a,b or a b)
    models, benchmarks, prompt_sets = split(args.models), split(args.benchmarks), split(args.prompt_set)

    manifest = yaml.safe_load(Path(args.manifest).read_text())
    known_sets = [SYSTEM, *(manifest.get("prompt_sets") or {})]
    for s in prompt_sets or []:
        if s not in known_sets:
            ap.error(f"unknown prompt set {s!r}; choose from {', '.join(known_sets)}")
    if args.logs_dir:
        root, source = Path(args.logs_dir), args.logs_dir
    else:
        root, sha = download(manifest, args.revision, models, benchmarks, args.include_legacy)
        source = f"{manifest['hf']['repo']} revision {sha}"
    out_dir = Path(args.out_dir)
    issues, summary = verify(manifest, root, out_dir, TokenCounter(), models, benchmarks, source,
                             args.include_legacy, prompt_sets)
    print_summary(issues, summary, out_dir / "verify_report.md")
    return 1 if any(i["action"] == "rerun" for i in issues) else 0


if __name__ == "__main__":
    sys.exit(main())
