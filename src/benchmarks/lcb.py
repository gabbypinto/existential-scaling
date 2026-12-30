import json
import re
import subprocess
import tempfile
import threading
from pathlib import Path

from datasets import load_dataset

from benchmarks.base import Benchmark


def load_lcb(version_tag: str, difficulty: str | None = None) -> list:
    ds = load_dataset(
        "livecodebench/code_generation_lite",
        version_tag=version_tag,
        split="test",
        trust_remote_code=True,
    )
    if difficulty:
        ds = [row for row in ds if row["difficulty"].lower() == difficulty.lower()]
    return list(ds)


def extract_code(response: str) -> str | None:
    """The last ```python block (the final solution, as in official LiveCodeBench; an earlier one
    can be a draft from reasoning the model continued after a budget-forced close), else the
    last ``` block, else raw code."""
    blocks = re.findall(r"```python\s*(.*?)```", response, re.DOTALL) \
        or re.findall(r"```\s*(.*?)```", response, re.DOTALL)
    if blocks:
        return blocks[-1].strip()
    # Fallback: strip FIM tokens, treat raw Python code directly (base models)
    cleaned = re.split(r"<\|fim_\w+\|>", response)[0].strip()
    if re.match(r"^(import |from |def |class |#)", cleaned):
        return cleaned
    return None


# Model-written programs run on the host's shared memory. With a whole sweep's requests
# in flight, at most this many run at once, each capped at 4 GiB of address space and
# first in line for the OOM killer, so a runaway program can't take the machine down.
_TEST_SLOTS = threading.BoundedSemaphore(4)
_RUN = 'ulimit -v 4194304; echo 1000 > /proc/self/oom_score_adj; exec python "$1"'


def run_against_tests(code: str, test_cases: list, timeout: int = 10) -> list[dict]:
    """test_cases: list of {"input": str, "output": str} dicts."""
    results = []
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(code)
        fname = f.name

    try:
        for i, tc in enumerate(test_cases):
            inp, expected = tc["input"], tc["output"]
            try:
                with _TEST_SLOTS:
                    proc = subprocess.run(
                        ["sh", "-c", _RUN, "lcb-test", fname],
                        input=inp,
                        capture_output=True,
                        text=True,
                        timeout=timeout,
                    )
                passed = proc.stdout.strip() == expected.strip()
                results.append({
                    "test":   i,
                    "passed": passed,
                    "stderr": proc.stderr[:300] if proc.stderr else None,
                })
            except subprocess.TimeoutExpired:
                results.append({"test": i, "passed": False, "stderr": "timeout"})
            except Exception as e:
                results.append({"test": i, "passed": False, "stderr": str(e)[:300]})
    finally:
        Path(fname).unlink(missing_ok=True)

    return results


class LCBBenchmark(Benchmark):
    def __init__(self):
        self._timeout = 10

    def load_problems(self, cfg: dict) -> list:
        self._timeout = cfg.get("timeout_per_test", 10)
        return load_lcb(cfg["release_version"], cfg.get("difficulty"))

    def get_question_text(self, row: dict) -> str:
        return row["question_content"]

    def get_label(self, row: dict) -> str:
        return f"{row['question_title']} ({row['platform']} / {row['difficulty']})"

    def _grade(self, row: dict, code: str | None) -> dict:
        """Run the extracted code against the row's public tests."""
        if code:
            test_results = run_against_tests(code, json.loads(row["public_test_cases"]), self._timeout)
            passed_all = sum(r["passed"] for r in test_results) == len(test_results)
        else:
            test_results, passed_all = [], False
        return {"extracted_code": code, "test_results": test_results,
                "passed_all_tests": passed_all, "correct": passed_all}

    def build_result(self, row: dict, thinking: str, answer: str, metrics: dict, elapsed: float) -> dict:
        return {
            "question_title":   row["question_title"],
            "platform":         row["platform"],
            "difficulty":       row["difficulty"],
            "thinking":         thinking,
            "raw_answer":       answer,
            **self._grade(row, extract_code(answer)),
        }

    needs_problems = True

    def regrade(self, rec: dict, row: dict | None = None) -> dict:
        """Re-runs the tests only when the extracted code changed."""
        code = extract_code(rec.get("raw_answer") or "")
        if code == rec.get("extracted_code"):
            return {}
        return self._grade(row, code)

    def build_summary_entry(self, row: dict, passing_rounds: list) -> dict:
        return {
            "question_title": row["question_title"],
            "platform":       row["platform"],
            "difficulty":     row["difficulty"],
        }
