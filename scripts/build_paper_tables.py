#!/usr/bin/env python3
r"""Paper tables, plot data and stats, all from data/v1/v1_clean.jsonl (nothing typed by hand).

Writes into the local Overleaf clone's data/ folder (--out-dir, default .overleaf/data; get the clone
with scripts/sync_overleaf.sh --pull, push the result with scripts/sync_overleaf.sh):
  plots/   acc_/tok_/think_<benchmark>.dat, tok_norm.dat, think_norm.dat
           (pgfplots; x = prompt index, one column per model, e.g. qwen3_5_4b)
  logs/    stats.txt   the src/analysis/prompt_stats.py report, every prompt against Baseline
  tables/  accuracy_table.tex           pass@1 per model x prompt, one block per benchmark
           aime_table.tex               AIME pass@1 (mean of 10 runs) with 95% bootstrap CI, and pass@10
           pearson_table.tex            r(output tokens, accuracy) across prompts, per model x benchmark
           mean_rank_table.tex          mean rank per prompt (1 = fewest output tokens)
           prompt_comparison_table.tex  Baseline vs each prompt on output tokens
           token_caps_table.tex         rows that reached the thinking budget or the output cap
           results_numbers.tex          \newcommand macros: Friedman results and token caps

Only the manifest's `prompts` (the system set) are used: rows of the other prompt sets
(`prompt_sets`, e.g. controls, paraphrase) are left out of every table, test and .dat file.

The tables have a fixed shape: a row for every model in DISPLAY (then any other model in the data)
and a block or column for every manifest benchmark, with "--" where there is no value yet (no
rows, a missing prompt, or judged rows not graded yet). A partial model x benchmark block shows the
prompts it has. Judged benchmarks (bullshit_bench, clear rate = share of responses scored 2) are in
the tables only; the tests, stats.txt and the .dat files use the complete blocks of the other
benchmarks. A model row is the manifest's base_model, so one row can hold different engines on
different benchmarks (each model x benchmark block is one run).

Checks, each exits 1 with a list:
  before writing  every row is within the token caps of --model-config (thinking budget plus the
                  manifest's token tolerance max(abs, rel x budget), max_tokens_configured, the output
                  cap), and a row at the output cap has hit_token_cap true
  after writing   every acc_*.dat value equals its accuracy_table.tex cell and AIME pass@1 to 4 decimals,
                  and every block in the tests has its .dat values

    python scripts/build_paper_tables.py
"""
import argparse
import contextlib
import io
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from paper_tex import esc, newcommands, num, write_tex

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src" / "analysis"))
from prompt_stats import aggregate, fmt_p, pearson_cell  # noqa: E402

SRC = "scripts/build_paper_tables.py"
REF = "Baseline"
FORCED_AT = 14995            # eval_base.py counts thinking >= 14995 tokens as a budget-forced stop
RESAMPLES, SEED = 10_000, 0  # bootstrap, as in backend_parity.py
FIELDS = ("model_id", "benchmark", "question_id", "prompt_id", "thinking_tokens",
          "total_output_tokens", "max_tokens_configured", "hit_token_cap", "is_correct")

# benchmark -> (name in block headers, short name for table columns)
BENCH_NAMES = {"aime24": ("AIME 2024", "AIME24"), "aime25": ("AIME 2025", "AIME25"),
               "global_mmlu_lite": ("Global MMLU Lite", "MMLU Lite"), "gpqa": ("GPQA Diamond", "GPQA"),
               "lcb": ("LiveCodeBench", "LCB"), "aa_omniscience": ("AA-Omniscience", "AA-Omni."),
               "social_iqa": ("Social IQA", "Social IQA"), "bullshit_bench": ("BullshitBench", "BullshitBench")}
# model row (base_model slug) -> name in the paper; also the row order. Every table lists all of them.
# Ministral 3 3B Base has no runs yet: its manifest entries need base_model: ministral-3-3b-base.
DISPLAY = {"deepseek_r1_distill_qwen_7b": "R1-Distill-Qwen-7B",
           "deepseek_r1_distill_llama_8b": "R1-Distill-Llama-8B",
           "qwen3_4b": "Qwen3-4B", "qwen3_8b": "Qwen3-8B",
           "qwen3_5_4b": "Qwen3.5-4B", "qwen3_5_9b": "Qwen3.5-9B", "qwen3_5_35b_a3b": "Qwen3.5-35B-A3B",
           "qwen3_6_27b": "Qwen3.6-27B", "qwen3_6_35b_a3b": "Qwen3.6-35B-A3B",
           "gemma_3_4b": "Gemma 3 4B", "gemma_3_12b": "Gemma 3 12B",
           "gemma_4_e2b": "Gemma 4 E2B", "gemma_4_e4b": "Gemma 4 E4B",
           "ministral_3_3b_base": "Ministral 3 3B Base", "ministral_3_3b_instruct": "Ministral 3 3B Instruct",
           "ministral_3_3b_reasoning": "Ministral 3 3B Reasoning"}
FRIEDMAN_MACROS = {"output tokens": "FriedmanOutput", "accuracy": "FriedmanAccuracy",
                   "thinking tokens": "FriedmanThinking", "answer tokens (output - thinking)": "FriedmanAnswer"}


def slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def model_name(m: str) -> str:
    return DISPLAY.get(m, esc(m))


def order_models(models) -> list[str]:
    return [m for m in DISPLAY if m in models] + sorted(m for m in models if m not in DISPLAY)


def p_tex(p: float) -> str:
    return "--" if p != p else "$" + fmt_p(p).replace("<", "{<}") + "$"


def prompt_head(p: str) -> str:
    """Predicted_Optimal -> two stacked lines."""
    words = p.split("_")
    return esc(p) if len(words) == 1 else r"\begin{tabular}[b]{@{}c@{}}" + r"\\".join(words) + r"\end{tabular}"


# ----------------------------------------------------------------------------- load and check

def load_v1(path: Path, manifest: dict) -> pd.DataFrame:
    """The rows of the system prompts (manifest `prompts`); other prompt sets are left out."""
    keep = set(manifest["prompts"])
    rows = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r["prompt_id"] in keep:
                rows.append({k: r[k] for k in FIELDS})
    df = pd.DataFrame(rows)
    base = {m: v["base_model"] for m, v in manifest["models"].items()}
    df["model"] = df.model_id.map(lambda m: slug(base[m]))
    df["is_correct"] = df.is_correct.astype(float)   # NaN: judged row not graded yet
    return df


def display_cells(df: pd.DataFrame) -> pd.DataFrame:
    """(model, benchmark, prompt_id) -> accuracy and mean output tokens, for every cell with rows.
    accuracy is NaN when any row of the cell is not graded yet, so a partly graded cell shows "--"."""
    out = df.groupby(["model", "benchmark", "prompt_id"]).agg(
        accuracy=("is_correct", "mean"), tokens=("total_output_tokens", "mean"),
        graded=("is_correct", "count"), rows=("is_correct", "size"))
    out.loc[out.graded < out.rows, "accuracy"] = np.nan
    return out[["accuracy", "tokens"]]


def judged_pearson(disp: pd.DataFrame, judged: set, prompts: list[str]) -> dict:
    """(model, benchmark) -> pearson_cell(tokens, accuracy) across prompts, for judged-benchmark blocks
    with tokens and accuracy for every prompt (those blocks are not in aggregate's tests)."""
    d = disp.reset_index()
    d = d[d.benchmark.isin(judged)]
    out = {}
    for key, g in d.groupby(["model", "benchmark"]):
        g = g.set_index("prompt_id").reindex(prompts)
        if g.tokens.notna().all() and g.accuracy.notna().all():
            out[key] = pearson_cell(g.tokens.to_numpy(), g.accuracy.to_numpy())
    return out


def clashes(df: pd.DataFrame) -> list[str]:
    """Two model folders for the same base model, benchmark and prompt."""
    owners = df.groupby(["model", "benchmark", "prompt_id"]).model_id.unique()
    return [f"{m} / {b} / {p}: rows from {', '.join(ids)}" for (m, b, p), ids in owners.items() if len(ids) > 1]


def cap_problems(df: pd.DataFrame, caps: dict, tol: int) -> list[str]:
    total = caps["thinking"] + caps["answer"]
    at_cap = df.total_output_tokens >= df.max_tokens_configured
    checks = {
        f"have max_tokens_configured != {total}": df.max_tokens_configured != total,
        "have more output tokens than max_tokens_configured": df.total_output_tokens > df.max_tokens_configured,
        f"think more than {caps['thinking']} + {tol} tokens": df.thinking_tokens > caps["thinking"] + tol,
        "stop at the output cap without hit_token_cap": at_cap & ~df.hit_token_cap.fillna(False).astype(bool),
    }
    out = []
    for what, bad in checks.items():
        for (m, b), g in df[bad].groupby(["model_id", "benchmark"]):
            out.append(f"{m} / {b}: {len(g)} rows {what} "
                       f"(max thinking {g.thinking_tokens.max():.0f}, max output {g.total_output_tokens.max():.0f})")
    return out


# ----------------------------------------------------------------------------- AIME

def aime_stats(df: pd.DataFrame) -> dict:
    """(model, benchmark, prompt) -> (pass@1, CI low, CI high, pass@10). The CI resamples questions,
    each with all its runs; pass@10 = share of questions solved in at least one run."""
    out = {}
    for key, g in df.groupby(["model", "benchmark", "prompt_id"]):
        per_q = g.groupby("question_id").is_correct
        means = per_q.mean().to_numpy()
        draws = np.random.default_rng(SEED).integers(0, len(means), size=(RESAMPLES, len(means)))
        lo, hi = np.percentile(means[draws].mean(1), [2.5, 97.5])
        out[key] = (g.is_correct.mean(), lo, hi, per_q.max().mean())
    return out


# ----------------------------------------------------------------------------- tables

def accuracy_table(acc: pd.Series, models: list[str], benches: list[str], prompts: list[str], samples: dict,
                   judged: set) -> tuple[str, dict]:
    """Longtable, one block per benchmark, a row per model; "--" where acc has no value.
    Returns the LaTeX and {(model, bench, prompt): cell text} for the cells with a value."""
    head = "Model & " + " & ".join(prompt_head(p) for p in prompts) + r" \\"
    out = [r"{\small\setlength{\tabcolsep}{4pt}", rf"\begin{{longtable}}{{l{'c' * len(prompts)}}}",
           r"\caption{Accuracy (pass@1) by system prompt. AIME 2024 and 2025: mean over 10 runs per question. "
           r"BullshitBench: clear rate, the share of responses the judge scored 2. --: no result yet.}"
           r"\label{tab:accuracy-raw}\\",
           r"\toprule", head, r"\midrule", r"\endfirsthead",
           r"\toprule", head, r"\midrule", r"\endhead",
           r"\bottomrule", r"\endlastfoot"]
    cells = {}
    for i, b in enumerate(benches):
        what = "clear rate" if b in judged else "pass@1"
        runs = f", mean of {samples[b]} runs" if samples[b] > 1 else ""
        if i:
            out.append(r"\midrule")
        out.append(rf"\multicolumn{{{len(prompts) + 1}}}{{l}}{{\textbf{{\textit{{{BENCH_NAMES[b][0]} {what}{runs}}}}}}} \\")
        for m in models:
            vals = []
            for p in prompts:
                v = acc.get((m, b, p), np.nan)
                vals.append("--" if pd.isna(v) else f"{v:.4f}")
                if not pd.isna(v):
                    cells[(m, b, p)] = vals[-1]
            out.append(f"{model_name(m)} & " + " & ".join(vals) + r" \\")
    out += [r"\end{longtable}}"]
    return "\n".join(out) + "\n", cells


def aime_table(aime: dict, models: list[str], benches: list[str], prompts: list[str]) -> tuple[str, dict]:
    """Longtable, a row per model x prompt; pass@1, 95% CI and pass@10 per AIME benchmark."""
    top = " & & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{BENCH_NAMES[b][0]}}}" for b in benches) + r" \\"
    rules = "".join(rf"\cmidrule(lr){{{3 + 3 * i}-{5 + 3 * i}}}" for i in range(len(benches)))
    head = "Model & Prompt" + r" & pass@1 & 95\% CI & pass@10" * len(benches) + r" \\"
    out = [r"{\small\setlength{\tabcolsep}{4pt}", rf"\begin{{longtable}}{{ll{'rcr' * len(benches)}}}",
           r"\caption{AIME pass@1 (mean over the 10 runs per question) with a 95\% bootstrap CI "
           rf"({num(RESAMPLES, digits=0)} resamples of the 30 questions, each with its 10 runs), and pass@10 "
           r"(share of questions solved in at least one of the 10 runs).}\label{tab:aime}\\",
           r"\toprule", top, rules, head, r"\midrule", r"\endfirsthead",
           r"\toprule", top, rules, head, r"\midrule", r"\endhead",
           r"\bottomrule", r"\endlastfoot"]
    cells = {}
    for i, m in enumerate(models):
        if i:
            out.append(r"\midrule")
        for j, p in enumerate(prompts):
            vals = []
            for b in benches:
                if (m, b, p) not in aime:
                    vals += ["--"] * 3
                    continue
                p1, lo, hi, p10 = aime[(m, b, p)]
                cells[(m, b, p)] = f"{p1:.4f}"
                vals += [f"{p1:.4f}", f"[{lo:.3f}, {hi:.3f}]", f"{p10:.4f}"]
            out.append(f"{model_name(m) if j == 0 else ''} & {esc(p.replace('_', ' '))} & " + " & ".join(vals) + r" \\")
    out += [r"\end{longtable}}"]
    return "\n".join(out) + "\n", cells


def float_table(tabular: list[str], caption: str, label: str) -> str:
    return "\n".join([r"\begin{table}[H]", r"\centering", r"\resizebox{\linewidth}{!}{%", *tabular, "}",
                      rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\end{table}"]) + "\n"


def pearson_table(pearson: dict, models: list[str], benches: list[str], n_prompts: int) -> str:
    out = [rf"\begin{{tabular}}{{l{'r' * len(benches)}}}", r"\toprule",
           "Model & " + " & ".join(BENCH_NAMES[b][1] for b in benches) + r" \\", r"\midrule"]
    for m in models:
        vals = []
        for b in benches:
            if (m, b) not in pearson:
                vals.append("--")
            elif pearson[(m, b)] is None:
                vals.append("n/a")
            else:
                r, p = pearson[(m, b)]
                vals.append(rf"$\mathbf{{{r:+.2f}}}$" if p < 0.05 else f"${r:+.2f}$")
        out.append(f"{model_name(m)} & " + " & ".join(vals) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}%"]
    return float_table(out, f"Pearson correlation $r$ between mean output tokens and accuracy across the "
                            f"{n_prompts} prompts, per model and benchmark. Bold: $p < 0.05$; n/a: no variance; "
                            f"--: no result for every prompt yet.",
                       "tab:pearson")


def mean_rank_table(ranks: pd.Series, prompts: list[str], n: int) -> str:
    top = ranks.max()
    vals = [rf"$\mathbf{{{ranks[p]:.2f}}}$" if ranks[p] == top else f"{ranks[p]:.2f}" for p in prompts]
    out = [rf"\begin{{tabular}}{{l{'r' * len(prompts)}}}", r"\toprule",
           "Prompt & " + " & ".join(prompt_head(p) for p in prompts) + r" \\", r"\midrule",
           "Mean rank & " + " & ".join(vals) + r" \\", r"\bottomrule", r"\end{tabular}%"]
    return float_table(out, f"Mean rank per prompt by output tokens (1 = fewest), over the {n} model "
                            r"$\times$ benchmark blocks.", "tab:mean_rank")


def comparison_table(rows: list[dict], n: int) -> str:
    out = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
           rf"Prompt & Diff. & {REF} $<$ & Sign $p$ & Holm & Wilcoxon $p$ & Holm \\", r"\midrule"]
    for r in rows:
        out.append(f"{esc(r['prompt'].replace('_', ' '))} & ${r['pct']:+.0f}\\%$ & {r['k']}/{r['n']} & "
                   f"{p_tex(r['sign_p'])} & {p_tex(r['sign_holm'])} & {p_tex(r['wx_p'])} & {p_tex(r['wx_holm'])} \\\\")
    out += [r"\bottomrule", r"\end{tabular}%"]
    return float_table(out, f"{REF} vs.\\ each prompt on output tokens, over the {n} model $\\times$ benchmark blocks. "
                            f"Diff.\\ = mean over blocks of ({REF} / prompt $-$ 1); negative means {REF} used fewer "
                            f"tokens. {REF} $<$ = blocks where {REF} used fewer tokens (ties dropped). Two-sided sign "
                            f"and Wilcoxon signed-rank tests, Holm-corrected across the {len(rows)} comparisons.",
                       "tab:prompt_comparison")


def caps_table(df: pd.DataFrame, caps: dict, models: list[str]) -> str:
    out = [r"\begin{tabular}{lrrrrr}", r"\toprule",
           r"Model & Rows & Thinking budget reached & Output cap hit & Max thinking & Max output \\", r"\midrule"]
    for m in models:
        g = df[df.model == m]
        if g.empty:
            out.append(f"{model_name(m)} & " + " & ".join(["--"] * 5) + r" \\")
            continue
        forced = 100 * (g.thinking_tokens >= FORCED_AT).mean()
        hit = 100 * g.hit_token_cap.fillna(False).astype(bool).mean()
        out.append(f"{model_name(m)} & {num(len(g), digits=0)} & {forced:.1f}\\% & {hit:.1f}\\% & "
                   f"{num(g.thinking_tokens.max(), digits=0)} & {num(g.total_output_tokens.max(), digits=0)} \\\\")
    out += [r"\bottomrule", r"\end{tabular}%"]
    return float_table(out, f"Token caps, over the rows of all benchmarks: thinking budget "
                            f"{num(caps['thinking'], digits=0)}, answer after a forced stop "
                            f"{num(caps['answer'], digits=0)}, total output {num(caps['thinking'] + caps['answer'], digits=0)}, "
                            f"context {num(caps['context'], digits=0)}. Thinking budget reached: rows with at least "
                            f"{num(FORCED_AT, digits=0)} thinking tokens. Output cap hit: rows that stopped at the "
                            "length limit.", "tab:token-caps")


def numbers(res: dict, caps: dict) -> str:
    values = {"FriedmanDf": num(len(res["prompts"]) - 1, digits=0)}
    for label, (chi, p, n) in res["friedman"].items():
        name = FRIEDMAN_MACROS[label]
        rel = "<.001" if p < 0.001 else f"={p:.3f}"
        values |= {name + "Chi": num(chi, digits=2), name + "P": rf"\ensuremath{{p{rel}}}", name + "N": num(n, digits=0)}
    values |= {"CapThinkingBudget": num(caps["thinking"], digits=0), "CapMaxAnswer": num(caps["answer"], digits=0),
               "CapTotalOutput": num(caps["thinking"] + caps["answer"], digits=0),
               "CapContextWindow": num(caps["context"], digits=0)}
    return newcommands(values)


# ----------------------------------------------------------------------------- check

def dat_mismatches(plots: Path, prompts: list[str], table: dict, aime: dict, expected: set) -> list[str]:
    """Every acc_*.dat value must be in the table and equal its cell to 4 decimals, and every cell in
    `expected` (the blocks in the tests) must have a .dat value. Other table cells (partial blocks,
    judged benchmarks) have no .dat value."""
    out, seen = [], set()
    for f in sorted(plots.glob("acc_*.dat")):
        bench = f.stem[len("acc_"):]
        dat = pd.read_csv(f, sep=" ")
        for _, row in dat.iterrows():
            for m in dat.columns[1:]:
                if pd.isna(row[m]):
                    continue
                key = (m, bench, prompts[int(row.x)])
                seen.add(key)
                want = f"{row[m]:.4f}"
                for name, cells in (("accuracy_table", table), ("aime_table", aime)):
                    if key in cells and cells[key] != want:
                        out.append(f"{name} {'/'.join(key)}: {cells[key]} vs {f.name} {want}")
                if key not in table:
                    out.append(f"accuracy_table has no cell for {'/'.join(key)} ({f.name} {want})")
    out += [f"accuracy_table cell {'/'.join(k)} has no {k[1]} .dat value" for k in sorted(expected - seen)]
    return out


# ----------------------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--v1", type=Path, default=ROOT / "data" / "v1" / "v1_clean.jsonl")
    ap.add_argument("--manifest", type=Path, default=ROOT / "configs" / "v1_manifest.yaml")
    ap.add_argument("--model-config", type=Path, default=ROOT / "configs" / "model.yaml",
                    help="the token caps the paper documents (thinking_budget, max_output_tokens, context_window)")
    ap.add_argument("--out-dir", type=Path, default=ROOT / ".overleaf" / "data",
                    help="the Overleaf clone's data/ folder (default: .overleaf/data)")
    args = ap.parse_args()

    manifest = yaml.safe_load(args.manifest.read_text())
    cfg = yaml.safe_load(args.model_config.read_text())
    caps = {"thinking": cfg["thinking_budget"], "answer": cfg["max_output_tokens"], "context": cfg["context_window"]}
    df = load_v1(args.v1, manifest)
    # the manifest's token tolerance, max(abs, rel x budget): re-counting thinking text can exceed what was generated
    chk = manifest["checks"]
    tol = max(chk["token_sum_abs_tolerance"], round(chk["token_sum_rel_tolerance"] * caps["thinking"]))
    problems = clashes(df) + cap_problems(df, caps, tol)
    if problems:
        print(f"{args.v1} breaks the documented setup ({args.model_config.name}). Leave these cells out "
              "(manifest exclude_cells, then rerun paper_pipeline.sh) or re-run them:", file=sys.stderr)
        for p in problems:
            print(f"  {p}", file=sys.stderr)
        return 1

    out = args.out_dir
    plots, tables = out / "plots", out / "tables"
    plots.mkdir(parents=True, exist_ok=True)
    for f in plots.glob("*.dat"):   # write_dat writes one file per benchmark present; drop old ones
        f.unlink()

    # the tests (and stats.txt, .dat files) use the benchmarks that are not judged
    judged = {b for b, c in manifest["benchmarks"].items() if c.get("judged")}
    tested = df[~df.benchmark.isin(judged)]
    cells = (tested.groupby(["model", "benchmark", "prompt_id"])
             .agg(accuracy=("is_correct", "mean"), tokens=("total_output_tokens", "mean"),
                  thinking=("thinking_tokens", "mean"))
             .reset_index().rename(columns={"prompt_id": "prompt"}))
    report = io.StringIO()
    with contextlib.redirect_stdout(report):
        res = aggregate(cells, REF, plots)
    info_path = args.v1.with_name("v1_build_info.json")
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    rel = os.path.relpath(plots, ROOT) if plots.resolve().is_relative_to(ROOT) else str(plots)
    head = (f"{args.v1.name}: {len(tested)} of {len(df)} rows from {info.get('hf_repo', '?')}@"
            f"{info.get('hf_revision', '?')}; judged benchmarks are in the tables only, not in these tests; "
            f"every prompt compared against {REF}\n\n")
    (out / "logs").mkdir(parents=True, exist_ok=True)
    (out / "logs" / "stats.txt").write_text(head + report.getvalue().replace(str(plots), rel))

    # the tables: every model x benchmark x prompt, "--" where there is no value
    test_prompts, n = res["prompts"], res["n"]
    prompts = manifest["prompts"]
    models = order_models(set(df.model) | set(DISPLAY))
    benches = list(manifest["benchmarks"])
    samples = {b: manifest["benchmarks"][b]["samples"] for b in benches}
    aime_benches = [b for b in benches if samples[b] > 1]
    disp = display_cells(df)
    aime = aime_stats(df[df.benchmark.isin(aime_benches)])
    tok = res["output tokens"]
    pearson = tok["pearson"] | judged_pearson(disp, judged, prompts)

    acc_tex, acc_cells = accuracy_table(disp.accuracy, models, benches, prompts, samples, judged)
    aime_tex, aime_cells = aime_table(aime, models, aime_benches, prompts)
    files = {"accuracy_table.tex": acc_tex, "aime_table.tex": aime_tex,
             "pearson_table.tex": pearson_table(pearson, models, benches, len(prompts)),
             "mean_rank_table.tex": mean_rank_table(tok["ranks"], test_prompts, n),
             "prompt_comparison_table.tex": comparison_table(tok["vs_ref"], n),
             "token_caps_table.tex": caps_table(df, caps, models),
             "results_numbers.tex": numbers(res, caps)}
    for name, body in files.items():
        write_tex(tables / name, body, SRC)

    expected = {(m, b, p) for m, b in res["acc"].index for p in test_prompts}
    mismatches = dat_mismatches(plots, test_prompts, acc_cells, aime_cells, expected)
    if mismatches:
        print("Tables and .dat files disagree:", file=sys.stderr)
        for m in mismatches:
            print(f"  {m}", file=sys.stderr)
        return 1
    print(f"{len(df)} rows; tables: {len(models)} models x {len(benches)} benchmarks; "
          f"tests: {n} model x benchmark blocks -> {out}/")
    print(f"  plots/  {len(list(plots.glob('*.dat')))} .dat files\n  logs/   stats.txt\n  tables/ {', '.join(files)}")
    print(f"Checked: all rows within the token caps; {len(acc_cells)} accuracy cells match their .dat values.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
