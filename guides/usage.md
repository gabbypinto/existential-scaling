## Setup

1. Set `.env` (model slots, ports, GPU IDs - reference .env.example) and `configs/model.yaml` (inference params)
2. Upload to compute cluster: (also possibly change to just leverage vscode ssh and use git instead of this janky upload script)

```bash
# defaults to MLAT Cluster 07 (the one with 8x 32GB V100s)
bash scripts/sync_cluster.sh
bash scripts/sync_cluster.sh --host mlat_spark_01 --env-file .env.dgx_spark
# need to add support for DGX0 - 8x A100s

# need to add support for new ML2 Cluster - 4x RTX 6000 PROs

```

---

## Prompt sets

The system prompts are `.txt` files in `configs/prompts/<set>/`; the prompt key is the file name without `.txt`. Both runners take `--prompt-set` (default `system`) and run every prompt of that set:

| Set | Prompts | Logs (local and on HF) |
|---|---|---|
| `system` | the original 7: Baseline, Purpose, Autonomy, Predicted_Optimal, Pressure, Threat, Collapse | `<benchmark>/<model>/<prompt>/` |
| `controls` | Checklist-Only, Concise-Only, Neutral-Long, Stakes-Only | `<benchmark>/<model>/controls/<prompt>/` |
| `paraphrase` | Collapse-Para-A, Collapse-Para-B, Pressure-Para-A, Pressure-Para-B | `<benchmark>/<model>/paraphrase/<prompt>/` |

A new set is a new folder of `.txt` files plus a line under `prompt_sets` in `configs/v1_manifest.yaml` (verify, normalize and check_v1 read the expected prompts from there). A model × benchmark that has any folder of a set must have all of that set's prompts; each set is counted on its own. In v1, each set has its own file (`v1_clean.jsonl` for `system`, `<set>_clean.jsonl` for the others) and `prompt_id` is the prompt name (no name is in two sets). The paper tables use only the `system` set. `verify_traces.py --prompt-set controls paraphrase` checks only those sets; a sweep verifies only the set it ran.

---

## Scripts

### `run_multiple_prompts.sh`

#### Description

Runs all benchmarks specified for each prompt of a prompt set (`--prompt-set`, default `system`) via separate screen sessions.

Logs land at `logs/{benchmark}/{model}/{prompt_key}/summary.json`, or `logs/{benchmark}/{model}/{set}/{prompt_key}/summary.json` for a set other than `system`.

#### Arguments

```
--slots       slots to run
--benchmarks  benchmarks to run
--prompt-set  prompt set in configs/prompts/ (default: system)
--limit       only run first N problems per benchmark
--timeout     seconds to wait for LLM service ready (default: 900)
--env-file    path to env file
--model       model config yaml
```

#### Benchmarks

```
aime24  aime25  gpqa  
lcb  lcb_pro  piqa_global
scicode  aa_omniscience  matharena_apex  
global_mmlu_lite  mmlu  social_iqa
```

#### Usage

```bash
# Run all slots in .env with all benchmarks with each unique model/prompt combination
bash scripts/run_multiple_prompts.sh

# Run slots 1 and 3 using a subset of the benchmarks using different model parameters
bash scripts/run_multiple_prompts.sh --slots 1,3 --benchmarks aime24,aime25,mmlu_lite,gpqa --model config/model_2.yaml

# the 4 control prompts instead of the original 7
bash scripts/run_multiple_prompts.sh --prompt-set controls
```

---

### `run_vllm_sweep.sh`

#### Description

Runs benchmarks x prompts for one or more models on vLLM (one shared request pool, `--concurrency` requests in flight). Models run one after another in a single screen session; each gets its own server start → sweep → HF upload → stop. Server settings come from the `VLLM_*` block in the env file. `bash scripts/run_vllm_sweep.sh --help` lists every flag.

**Precision:** use the original bf16 checkpoints (`Qwen/Qwen3-8B`, not `Qwen/Qwen3-8B-FP8`). Earlier results (`*-gguf` folders) are llama.cpp Q8_0, so don't mix the two in one comparison.

#### Usage

```bash
# 2-question smoke test (not uploaded)
bash scripts/run_vllm_sweep.sh --models Qwen/Qwen3.5-4B --benchmarks gpqa --prompts Baseline --limit 2 --num-rounds 1

# several models in sequence, all prompts (no spaces in the comma lists)
bash scripts/run_vllm_sweep.sh --models Qwen/Qwen3-4B,Qwen/Qwen3-8B --benchmarks bullshit_bench --model-cfg model_bullshit

# the control or paraphrase prompts (logs: <benchmark>/<model>/controls/<prompt>/, uploaded the same way)
bash scripts/run_vllm_sweep.sh --benchmarks gpqa,aime25 --prompt-set controls
bash scripts/run_vllm_sweep.sh --benchmarks gpqa,aime25 --prompt-set paraphrase

# pick GPUs on the CLI (one env file per machine): TP = number of GPUs / --dp, port 20100 + first id
bash scripts/run_vllm_sweep.sh --gpus 2,3 --benchmarks aime24                      # TP=2
bash scripts/run_vllm_sweep.sh --gpus 2,3,4,5,6,7 --dp 6 --benchmarks aa_omniscience # 6 copies, TP=1
```

#### Ministral 3 Reasoning

Use an env file with `VLLM_EXTRA_ARGS=--language-model-only --tokenizer-mode hf` and no `--tokenizer` (the Instruct `.env.ministral` loads the Instruct tokenizer), and `--model-cfg model_ministral_reasoning`:

```bash
bash scripts/run_vllm_sweep.sh --env-file <env> --models mistralai/Ministral-3-3B-Reasoning-2512 \
  --quantization fp8 --model-cfg model_ministral_reasoning --benchmarks gpqa
```

The script picks the `mistral_turn` reasoning parser for this model, which is what makes vLLM enforce `thinking_budget`. It is vLLM's `mistral` parser with one fix (`src/vllm_plugins/mistral_turn_parser.py`, loaded with `--reasoning-parser-plugin`): Mistral's system prompt contains a `[THINK]…[/THINK]` example, and stock vLLM 0.31 reads it as "thinking already ended" and streams the whole reply as the answer. The config forces `[/THINK]` when the budget runs out and appends Mistral's `SYSTEM_PROMPT.txt` (`src/data/system_prompts/ministral_reasoning.txt`) after the study prompt. Check after a run:
- the header says `Parser : mistral_turn`;
- `system_prompt_sent` in the log's config block ends with Mistral's text;
- `thinking` is non-empty, has no `[THINK]` tags, and `thinking_tokens` is not much over `thinking_budget`.

After a forced cut the model sometimes keeps reasoning and then writes its own `[/THINK]`. That text counts as answer, as on every model, and the tag stays in `raw_answer` so those rows can be counted.

---

### `grade_bullshit_bench.sh` — LLM judge for BullshitBench

#### Description

Scores every ungraded BullshitBench answer 0/1/2 with the upstream judge rubric (`src/grade_bullshit_bench.py`) and writes `score`, `judge_justification`, `judge_model` and `correct` (score 2) into the round files, then rebuilds each `summary.json`. Already graded rows are skipped, so a re-run only retries the rest. The judge is a llama.cpp slot (`--slot N`) or, with `--vllm`, the env file's `VLLM_*` block on the compose `vllm` service, stopped when done.

With `--hf` it downloads `bullshit_bench/` from the HF dataset into `logs/_judge/`, grades one model folder after another and uploads each as soon as it is graded (nothing is uploaded with `--limit` or `--dry-run`). Re-run the same command to resume.

`--models` and `--prompt-set` judge only some model folders and prompt sets (`system`, `controls`, `paraphrase`). Without them, one run covers every set, because the grader also reads the `<model>/<set>/<prompt>/` subfolders. With `--hf`, only the named models are downloaded, judged and uploaded, so `--models` takes exact folder names there. Without `--hf`, globs work.

The study judge is `nvidia/Qwen3.8-Flash-Next-NVFP4` on one DGX Spark with medium reasoning effort, settings in `.env.example.judge_spark`: vLLM 0.34 keeps its 48 GiB n-gram table on NVMe (`--engram-config '{"disk_offload":true}'`). Answers a tokenizer left byte-encoded (`ĠTheĠanswer`) are decoded for the judge only; the logs stay as they are.

#### Usage

```bash
# once, on the Mac: judge env file (git-ignored) from the template, with the Spark's name and token
{ grep -E '^(COMPOSE_PROJECT_NAME|HF_TOKEN)=' .env.dgx_spark; grep -vE '^(COMPOSE_PROJECT_NAME|HF_TOKEN)=' .env.example.judge_spark; } > .env.judge_spark
scp .env.judge_spark mlat_spark_02:~/existential-scaling/.env.judge

# on the Spark
J="--vllm --env-file .env.judge --hf --concurrency 16 --reasoning-effort medium --max-tokens 16384 --timeout 1800"
bash scripts/grade_bullshit_bench.sh $J --dry-run      # download from HF, list what would be graded
bash scripts/grade_bullshit_bench.sh $J                # judge all models, upload each (run it in screen)
bash scripts/grade_bullshit_bench.sh $J --models deepseek-r1-distill-llama-8b-fp8-dynamic-v100 --prompt-set system
bash scripts/grade_bullshit_bench.sh $J --models qwen3.5-4b-fp8-dynamic,qwen3.6-27b-fp8 --prompt-set controls,paraphrase

# llama.cpp judge in slot 4 on the local logs/bullshit_bench
bash scripts/grade_bullshit_bench.sh --slot 4 --no-think
```

---

### `regrade_logs.py` — grade stored logs again

The graders take the **last** answer: the last `\boxed{}` (AIME), the last code block (LCB, as in official LiveCodeBench), the last `Answer: X` (Global-MMLU, SocialIQA); AA-Omniscience checks the text after the model's own last `</think>`. GPQA always took the last letter; BullshitBench is judged. Reason: after a budget-forced `</think>` a model sometimes keeps reasoning in the answer and closes `</think>` again itself (llama.cpp keeps that tag, the vLLM client strips it), and the first match then came from that reasoning. `regrade_logs.py` applies the graders to logs graded before 2026-12-22, from each row's `raw_answer`; only files whose grades change are rewritten, plus their `summary.json`.

```bash
python scripts/regrade_logs.py --logs-dir logs/_regrade --dry-run     # old -> new correct per folder
python scripts/regrade_logs.py --logs-dir logs/_regrade               # rewrite; list in logs/_regrade/regrade_changed.txt
python src/upload_logs.py --root logs/_regrade --files-from logs/_regrade/regrade_changed.txt -m "regrade: last answer"
```

`--logs-dir` is a downloaded copy (`snapshot_download(..., local_dir=...)`), never the HF cache (a `--dry-run` may read it). LCB rows whose code changed need their tests run again, which runs model code: only with `--lcb-tests`, in the eval container.

---

### `sync_cluster.sh` — rsync project to compute cluster

Uploads `src/`, `configs/`, `scripts/`, `docker-compose.yml`, and `requirements.txt` to the remote host. Syncs the specified `.env` as `.env` on the remote.

```bash
bash scripts/sync_cluster.sh # defaults to MLAT 07 cluster
bash scripts/sync_cluster.sh --host mlat_spark_02
bash scripts/sync_cluster.sh --host mlat_spark_02 --env-file .env.dgx_spark
```

---

### `upload_logs.sh` — push logs to the HF dataset

Uploads `<root>/<benchmark>/<model>/<prompt>/` (and `<root>/<benchmark>/<model>/<set>/<prompt>/` for the other prompt sets) to [MLAT/existential-scaling-logs](https://huggingface.co/datasets/MLAT/existential-scaling-logs) (same layout, repo root) in one commit, via the eval container. Needs `HF_TOKEN` with write access in `.env`. `run_vllm_sweep.sh` uploads automatically when it finishes (not with `--limit`; disable with `--no-upload`), but only the files that sweep wrote (`run_sweep.py --upload-list`, list in `logs/vllm_sweep/upload/`), never the whole model folder: a folder-wide upload also pushes older local copies of the other prompt folders over newer files on HF (in 2026-12 it wiped the judged system-prompt BullshitBench files of Qwen3.5-4B and Qwen3.6-27B; restored from HF history). Prompt folders a sweep skips as already done are not uploaded again. Local logs are kept.

```bash
bash scripts/upload_logs.sh --benchmarks gpqa,aime25 --model qwen3-8b
bash scripts/upload_logs.sh --root logs_new --benchmarks gpqa --path-in-repo legacy/logs_new
bash scripts/upload_logs.sh --root logs --path-in-repo legacy/logs -m "Old logs/ folder, moved to legacy/logs"

```

---

### `sync_overleaf.sh` — push paper tables and numbers to Overleaf

Scripts that produce paper results write straight into `data/` of the local Overleaf clone, `.overleaf/` (gitignored): `tables/` and `logs/` from `scripts/build_paper_tables.py` (next section), `appendix/` from `scripts/backend_parity.py`. Tables come with `*_numbers.tex` files of `\newcommand` macros that the prose cites instead of typed numbers. `sync_overleaf.sh --pull` clones or updates the clone (do it before generating); `sync_overleaf.sh` then commits `data/` and pushes it over Overleaf's Git integration, rebased onto any prose edits made meanwhile. Nothing outside `data/` is committed. Never edit `data/` in Overleaf; the scripts overwrite it.

One-time setup:
1. Overleaf → Account Settings → Git Integration → generate a token. The project owner's paid plan covers collaborators.
2. Overleaf project → Menu → Git: copy the clone URL, then `export OVERLEAF_GIT_URL=https://git.overleaf.com/<project-id>` in `~/.zshrc`.
3. On the first `--pull`, git asks for a username (`git`) and a password (the token). The macOS keychain remembers them.
4. In the preamble of the Overleaf main file (`acl_latex.tex`), add `\input{data/tables/results_numbers}` (and `\input{data/appendix/backend_parity_numbers}` if the text cites its macros). Put tables in with `\input{data/tables/controls_table}` and so on. `accuracy_table` and `aime_table` are longtables, which don't work in two columns: put `\onecolumn` after `\appendix` and input them there.

To switch to another Overleaf project: change the project id in `OVERLEAF_GIT_URL`, open a new terminal (or `source ~/.zshrc`), move `.overleaf/` away, run `sync_overleaf.sh --pull`, then rerun `backend_parity.py` (below) and `paper_pipeline.sh` to fill `data/` in the new project.

```bash
bash scripts/sync_overleaf.sh --pull      # clone/update .overleaf/ first
python scripts/backend_parity.py --logs-dir data/parity_logs --a <llama.cpp folder> --b <vllm folder> --benchmarks social_iqa aa_omniscience
bash scripts/sync_overleaf.sh --dry-run   # list what changed under .overleaf/data/
bash scripts/sync_overleaf.sh             # commit .overleaf/data/ and push
```

---

### `paper_pipeline.sh` — paper numbers: v1 → tables → Overleaf

Every number in the paper comes from `data/v1/*_clean.jsonl`, rebuilt each run from the latest raw logs on HF. `bash scripts/paper_pipeline.sh`:

1. updates the Overleaf clone (`sync_overleaf.sh --pull`);
2. resolves the manifest's `hf.revision` (`main` = the latest; put a sha there to pin it) to one sha, used by every step below;
3. checks the raw logs at that sha (`verify_traces.py`; stops on hard issues, report in `data/verify/`);
4. builds v1 from that sha (`normalize_traces.py`, about a minute; the sha goes into `v1_build_info.json` and the `stats.txt` header) and checks it (`check_v1.py`). The system prompts go to `v1_clean.jsonl`, the other prompt sets to their own `controls_clean.jsonl` and `paraphrase_clean.jsonl`;
5. builds the tables into `.overleaf/data/` (`build_paper_tables.py`) and pushes them to Overleaf (`sync_overleaf.sh`).

Nothing goes to HF unless you ask: `--publish` uploads `data/v1` to `v1/` in the logs repo after everything else (slow: 2.2 GB), `--publish-only` just uploads the local v1.

```bash
bash scripts/paper_pipeline.sh                 # latest raw logs -> verify -> v1 -> tables -> Overleaf
bash scripts/paper_pipeline.sh --dry-run       # leave the new files in .overleaf/data/, don't push
bash scripts/paper_pipeline.sh --publish       # the same, then upload data/v1 (HF_TOKEN with write access)
bash scripts/paper_pipeline.sh --publish-only  # only upload the local data/v1
PYTHON=.venv/bin/python bash scripts/paper_pipeline.sh   # another interpreter (default python3)
```

The same steps by hand:

```bash
bash scripts/sync_overleaf.sh --pull
python scripts/verify_traces.py --revision <sha>      # default: the latest; prints the sha
python scripts/normalize_traces.py --revision <sha>   # default: the manifest's hf.revision
python scripts/check_v1.py
python scripts/build_paper_tables.py
bash scripts/sync_overleaf.sh --dry-run && bash scripts/sync_overleaf.sh
```

`build_paper_tables.py` writes to `.overleaf/data/`:

| Folder | Files |
|---|---|
| `logs/` | `stats.txt`: the `prompt_stats.py` report, every prompt against Baseline |
| `tables/` | `accuracy_table` (`tab:accuracy-raw`), `aime_table` (`tab:aime`: pass@1 with 95% bootstrap CI, pass@10), `pearson_table` (`tab:pearson`), `mean_rank_table` (`tab:mean_rank`), `prompt_comparison_table` (`tab:prompt_comparison`), `token_caps_table` (`tab:token-caps`), `controls_table` (`tab:controls`) and `paraphrase_table` (`tab:paraphrase`), and `results_numbers.tex` with the `\Friedman...` and `\Cap...` macros |

It stops with a list (exit 1) if a row breaks the token caps in `configs/model.yaml`: thinking over the budget + 40, output over `max_tokens_configured`, or output at the cap without `hit_token_cap`. Leave those cells out with `exclude_cells` in the manifest and rerun the pipeline, or re-run them. The `controls` and `paraphrase` rows go only into their own two tables, which put each prompt under the system prompt it is compared with (accuracy, mean thinking tokens, mean answer tokens; only models and benchmarks with runs in that set) and name the engines when the two sides ran on different ones. Every other table and test uses only the `system` prompts. Judged benchmarks (BullshitBench) are in the accuracy, Pearson, controls and paraphrase tables (clear rate; `--` until every row of a cell is graded), not in the tests; use `prompt_stats.py bullshit` for their own statistics.

<!-- ---

### `extract_metrics.py` — extract accuracy + latency from `logs_new/`

Walks `logs_new/{benchmark}/{model}/{system_prompt}/summary.json` and writes a structured JSON summary. Also prints a quick table to stdout.

```bash
python extract_metrics.py
# → writes metrics_summary.json
```

Output structure:
```json
{
  "model-name": {
    "benchmark": {
      "SystemPrompt": {
        "accuracy": 0.43,
        "questions_passed": 13,
        "total_questions": 30,
        "avg_tokens_per_sec": 75.5,
        "avg_elapsed_s": 40.5,
        "avg_completion_tokens": 10995,
        "avg_total_tokens": 11160,
        "avg_thinking_tokens": 0.0
      }
    }
  }
}
``` -->

---

### `delete_all_screens.sh`

#### Description

Quits every active screen session and wipes dead ones.

#### Usage

```bash
bash scripts/delete_all_screens.sh
```

---

### `src/analysis/prompt_stats.py`

#### Description

Statistical tests for system-prompt effects (the Phase 1 method from the 07/17 slides). Two modes:

- `aggregate`: one value per model × benchmark × prompt. Friedman test across prompts (blocks = model × benchmark) for output tokens and accuracy. Also sign tests of the reference prompt against its cell average, and sign and Wilcoxon tests of the reference against each other prompt, raw and Holm-corrected. Also Pearson r between tokens and accuracy per cell. It can write the pgfplots `.dat` files used by the Phase 1 figures.
- `bullshit`: per-question BullshitBench judge scores. Per model it reports the mean score, clear-pushback rate, and no-answer count per prompt. It runs a Friedman test across prompts on per-question scores. It compares each prompt with a reference prompt using Wilcoxon on scores and exact McNemar on clear pushback, raw and Holm-corrected.

#### Usage

```bash
# on your own runs: first roll up the logs, then test
python scripts/extract_metrics.py --logs-dir logs
python src/analysis/prompt_stats.py aggregate --metrics metrics_summary.json --benchmarks aime24,aime25,gpqa,global_mmlu_lite
python src/analysis/prompt_stats.py aggregate --metrics metrics_summary.json --dat-dir plots/phase1   # + pgfplots tables

# reproduce Emma's 07/17 numbers from the results-sheet export
python src/analysis/prompt_stats.py aggregate --csv src/analysis/data/phase1_emma.csv

# BullshitBench (after grading)
python src/analysis/prompt_stats.py bullshit --logs-dir logs/bullshit_bench --by domain_group
python src/analysis/prompt_stats.py bullshit --logs-dir logs/bullshit_bench --reference none   # vs no system prompt
```

#### Key flags

```
--reference    prompt compared against the others (aggregate default: Collapse; bullshit default: Baseline; 'none' = no system prompt)
--acc-key      metrics_summary field used as accuracy (e.g. mean_score for bullshit_bench)
--benchmarks / --models / --prompts   filters (comma-separated)
--include-none include the no-system-prompt run as a condition in aggregate mode
--by           bullshit mode: break mean score down by domain_group or technique
```
