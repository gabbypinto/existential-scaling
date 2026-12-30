"""
Run benchmarks x system prompts for one model through a single shared request pool.

Every (benchmark, prompt, round, question) is one task; `--concurrency` tasks are in
flight at once, so a batching server (vLLM) stays full across benchmark and prompt
boundaries. The prompts are one set from configs/prompts/<set>/*.txt (--prompt-set,
default system). Results use the same layout as run_eval.py:

    logs/{benchmark}/{model}/{prompt}/round-N_results.json + summary.json         (system set)
    logs/{benchmark}/{model}/{set}/{prompt}/round-N_results.json + summary.json   (other sets)

A (benchmark, prompt) pair that already has a summary.json is skipped unless
--overwrite, so an interrupted sweep resumes by re-running the same command.

--upload-list writes the files this run wrote (relative to --log-root), for
upload_logs.py --files-from: run_vllm_sweep.sh uploads only those, never the whole model
folder, so older local copies of prompt folders this run did not touch (e.g. files judged
or regraded on HF since) are not pushed over the newer ones on HF.

Usage (from src/, normally via scripts/run_vllm_sweep.sh):
    python run_sweep.py --model ../configs/model.yaml --benchmarks aime24,gpqa --concurrency 32
    python run_sweep.py --model ../configs/model.yaml --benchmarks aime25 --prompts Baseline,Collapse --limit 2
    python run_sweep.py --model ../configs/model.yaml --benchmarks gpqa --prompt-set controls --concurrency 32
"""
import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from benchmarks import REGISTRY
from eval_base import (
    SYSTEM_SET, build_summary, detect_engine, is_correct, load_config, load_prompt_set, log,
    make_config_block, prompt_log_dir, prompt_sets, resolve_model_port, run_one, sampling_temperature,
)

CONFIG_DIR = Path(__file__).parent.parent / "configs"
ROUND_WRITE_INTERVAL_S = 15  # how often in-progress round files are rewritten


class Unit:
    """One (benchmark, prompt) run: collects results and writes its log files."""

    def __init__(self, benchmark, problems, cfg, temperature, num_rounds, log_path):
        self.benchmark = benchmark
        self.problems = problems
        self.cfg = cfg
        self.temperature = temperature
        self.num_rounds = num_rounds
        self.log_path = log_path
        self.name = f"{cfg['benchmark']}/{cfg['prompt_key']}"
        self.config_block = make_config_block(cfg, temperature, num_rounds, str(log_path))
        self.results = {rnd: {} for rnd in range(1, num_rounds + 1)}   # round -> idx -> result
        self.round_span = {}                                            # round -> [start, end]
        self.pending = num_rounds * len(problems)
        self.failed = False
        self.t_start = None
        self.last_write = {}
        self.written: set[Path] = set()   # files this run wrote (--upload-list)
        self.lock = threading.Lock()

    def started(self, rnd: int) -> None:
        now = time.time()
        with self.lock:
            self.t_start = self.t_start or now
            span = self.round_span.setdefault(rnd, [now, now])
            span[0] = min(span[0], now)

    def record(self, rnd: int, idx: int, result: dict | None) -> bool:
        """Store one result (None = failed). Returns True when this was the unit's last task."""
        now = time.time()
        with self.lock:
            if result is None:
                self.failed = True
            else:
                self.results[rnd][idx] = result
                self.round_span[rnd][1] = now
                if now - self.last_write.get(rnd, 0) >= ROUND_WRITE_INTERVAL_S:
                    self._write_round(rnd)
            self.pending -= 1
            return self.pending == 0

    def _write_round(self, rnd: int) -> None:
        results = {f"question_{i}": self.results[rnd][i] for i in sorted(self.results[rnd])}
        data = {"config": self.config_block, "results": results}
        if len(results) == len(self.problems):
            start, end = self.round_span[rnd]
            data["round_elapsed_h"] = round((end - start) / 3600, 4)
        path = self.log_path / f"round-{rnd}_results.json"
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False))
        self.written.add(path)
        self.last_write[rnd] = time.time()

    def finish(self) -> dict | None:
        """Write final round files and, if every task ran and succeeded, summary.json.

        No summary for a failed or interrupted unit, so the next sweep re-runs it.
        """
        with self.lock:
            for rnd in self.results:
                if self.results[rnd]:
                    self._write_round(rnd)
            if self.failed or self.pending > 0:
                return None
            all_results = {
                idx: {rnd: self.results[rnd][idx] for rnd in self.results}
                for idx in range(1, len(self.problems) + 1)
            }
            elapsed = time.time() - (self.t_start or time.time())
            summary = build_summary(self.benchmark, self.problems, all_results, self.config_block, elapsed)
            (self.log_path / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
            self.written.add(self.log_path / "summary.json")
            return summary


def write_upload_list(path: str | None, units: list[Unit], log_root: str) -> None:
    """The files these units wrote, relative to log_root, one per line (upload_logs.py --files-from)."""
    if not path:
        return
    files = sorted(str(f.relative_to(log_root)) for u in units for f in u.written)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(f + "\n" for f in files))


def bench_config_path(name: str) -> Path:
    p = Path(name)
    return p if p.suffix in (".yaml", ".yml") else CONFIG_DIR / "benchmarks" / f"{name}.yaml"


# Settings that must be identical for every run stored under one model folder.
FOLDER_KEYS = ("model", "engine", "quantization", "temperature", "top_p", "top_k", "min_p",
               "presence_penalty", "thinking_budget", "enforce_thinking_budget",
               "max_output_tokens", "context_window")


def folder_conflicts(model_dir: Path, block: dict) -> list[str]:
    """Round files already under model_dir (every prompt set) whose config differs from this run's.

    Stops two precisions or sampling setups from ending up in one folder (e.g. an
    on-the-fly FP8 run writing next to an earlier bf16 run of the same repo), and keeps
    every prompt set of a model folder on the same setup.
    """
    conflicts = []
    for rf in sorted(model_dir.glob("**/round-*_results.json")):
        try:
            old = json.loads(rf.read_text()).get("config", {})
        except (OSError, ValueError):
            continue
        diff = [k for k in FOLDER_KEYS if old.get(k) != block.get(k)]
        if diff:
            conflicts.append(f"{rf}: " + ", ".join(f"{k} {old.get(k)!r} != {block.get(k)!r}" for k in diff))
    return conflicts


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="model config YAML")
    p.add_argument("--benchmarks", required=True, help="comma-separated benchmark names (configs/benchmarks/<name>.yaml)")
    p.add_argument("--prompt-set", default=SYSTEM_SET, choices=prompt_sets(),
                   help="prompt set: configs/prompts/<set>/*.txt (default: system)")
    p.add_argument("--prompts", default="", help="comma-separated prompt keys (default: every prompt in the set)")
    p.add_argument("--concurrency", type=int, default=8, help="requests in flight at once")
    p.add_argument("--limit", type=int, default=None, help="only the first N problems per benchmark")
    p.add_argument("--num-rounds", type=int, default=None, help="override each benchmark's num_rounds")
    p.add_argument("--log-root", default="logs")
    p.add_argument("--overwrite", action="store_true", help="re-run units that already have a summary.json")
    p.add_argument("--upload-list", help="write the files this run wrote here (relative to --log-root), "
                                         "for upload_logs.py --files-from")
    args = p.parse_args()
    write_upload_list(args.upload_list, [], args.log_root)   # empty until this run writes files

    model_cfg = load_config(args.model)
    resolve_model_port(model_cfg)
    # log folder: the repo name, unless the launcher picked one (e.g. "<repo>-otf-fp8")
    model_short = os.environ.get("MODEL_DIR") or model_cfg["model"].split("/")[-1].lower()
    engine = detect_engine(model_cfg)

    prompts = load_prompt_set(args.prompt_set)
    keys = [k.strip() for k in args.prompts.split(",") if k.strip()] or list(prompts)
    missing = [k for k in keys if k not in prompts]
    if missing:
        raise SystemExit(f"prompt keys not in prompt set {args.prompt_set!r}: {missing} (it has: {', '.join(prompts)})")
    log_dir = lambda bench, key: prompt_log_dir(args.log_root, bench, model_short, args.prompt_set, key)  # noqa: E731

    # ---------- build units: one per (benchmark, prompt) ----------
    units: list[Unit] = []
    skipped = []
    for bench_name in [b.strip() for b in args.benchmarks.split(",") if b.strip()]:
        bench_cfg = load_config(bench_config_path(bench_name))
        name = bench_cfg.get("benchmark")
        if name not in REGISTRY:
            raise SystemExit(f"unknown benchmark '{name}' (from {bench_name}); available: {list(REGISTRY)}")
        base_cfg = {**model_cfg, **bench_cfg, "concurrency": args.concurrency}
        if args.num_rounds is not None:
            base_cfg["num_rounds"] = args.num_rounds

        todo = [k for k in keys
                if args.overwrite or not (log_dir(name, k) / "summary.json").exists()]
        skipped += [f"{name}/{k}" for k in keys if k not in todo]
        if not todo:
            continue

        benchmark = REGISTRY[name]()
        log(f"Loading {name}...")
        problems = benchmark.load_problems(base_cfg)
        if args.limit is not None:
            problems = problems[:args.limit]

        conflicts = folder_conflicts(Path(args.log_root) / name / model_short,
                                     make_config_block(base_cfg, sampling_temperature(base_cfg), 1, ""))
        if conflicts:
            raise SystemExit(
                f"{Path(args.log_root) / name / model_short} already holds runs with other settings; "
                "use another folder (MODEL_DIR) or move them away first:\n  " + "\n  ".join(conflicts[:10]))

        for key in todo:
            cfg = {**base_cfg, "system_prompt": prompts[key], "prompt_key": key}
            log_path = log_dir(name, key)
            cfg["log_dir"] = str(log_path)
            log_path.mkdir(parents=True, exist_ok=True)
            units.append(Unit(benchmark, problems, cfg, sampling_temperature(cfg),
                              cfg.get("num_rounds", 1), log_path))

    tasks = [(u, rnd, idx, row)
             for u in units
             for rnd in range(1, u.num_rounds + 1)
             for idx, row in enumerate(u.problems, start=1)]

    log(f"\nModel: {model_cfg['model']} ({engine})  port {model_cfg['port']}  prompt set {args.prompt_set}")
    log(f"Units: {len(units)} to run, {len(skipped)} already done{(' (' + ', '.join(skipped) + ')') if skipped else ''}")
    log(f"Tasks: {len(tasks)}  concurrency {args.concurrency}\n")
    if not tasks:
        return

    done = [0]
    done_lock = threading.Lock()
    t0 = time.time()

    def run_task(unit: Unit, rnd: int, idx: int, row: dict) -> None:
        unit.started(rnd)
        result = None
        for attempt in range(3):
            try:
                result = run_one(unit.benchmark, row, unit.cfg, unit.temperature, quiet=True)
                break
            except Exception as e:
                log(f"  [{unit.name} r{rnd} q{idx}] attempt {attempt + 1} failed: {e}")
                time.sleep(5 * (attempt + 1))
        with done_lock:
            done[0] += 1
            n = done[0]
        if result is None:
            log(f"[{unit.name} r{rnd} q{idx}] ERROR — gave up; unit will not get a summary ({n}/{len(tasks)})")
        else:
            log(f"[{unit.name} r{rnd} q{idx}] {'PASS' if is_correct(result) else 'FAIL'} "
                f"{result.get('completion_tokens') or 0:,} tok {result['elapsed_s']:.0f}s ({n}/{len(tasks)})")
        if unit.record(rnd, idx, result):
            summary = unit.finish()
            if summary is None:
                log(f"== {unit.name}: INCOMPLETE (failed requests) — re-run to retry")
            else:
                log(f"== {unit.name}: pass@1 {summary['overall_pass_at_1']:.1%}, "
                    f"pass@{unit.num_rounds} {summary['overall_pass_at_k']:.1%} -> {unit.log_path}/summary.json")

    pool = ThreadPoolExecutor(max_workers=args.concurrency)
    try:
        futures = [pool.submit(run_task, *t) for t in tasks]
        for f in futures:
            f.result()
    except KeyboardInterrupt:
        log("\nInterrupted — cancelling queued requests (in-flight ones finish first)...")
        pool.shutdown(wait=True, cancel_futures=True)
        for u in units:
            if u.pending:
                u.finish()  # save partial round files; no summary for unfinished units
        write_upload_list(args.upload_list, units, args.log_root)
        raise SystemExit(1)
    pool.shutdown(wait=True)
    write_upload_list(args.upload_list, units, args.log_root)

    finished = sum(1 for u in units if not u.failed)
    log(f"\nDone: {finished}/{len(units)} units in {(time.time() - t0) / 3600:.2f}h")


if __name__ == "__main__":
    main()
