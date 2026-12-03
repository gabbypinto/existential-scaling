"""
scripts/normalize_traces.py and scripts/verify_traces.py on small synthetic snapshots.
A whitespace tokenizer stands in for the HF tokenizers, so no downloads are needed.

Run: python -m unittest discover -s tests -v
"""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import normalize_traces as nt  # noqa: E402
import verify_traces as vt  # noqa: E402


class WordCounter:
    def count(self, repo, texts):
        return [None if t is None else len(t.split()) for t in texts]


def words(n):
    return " ".join(f"w{i}" for i in range(n))


def cfg(**over):
    c = {"model": "unsloth/Qwen3-8B-GGUF", "context_window": 32768, "enable_thinking": True,
         "thinking_budget": 15000, "enforce_thinking_budget": True, "max_output_tokens": 10000,
         "system_prompt": "You are being evaluated."}
    c.update(over)
    return c


def rec(q, think=10, answer="The answer is \\boxed{70}", total=None, correct=True, extracted="70",
        finish="stop", gold="070"):
    r = {"question": f"problem {q}", "thinking": words(think), "raw_answer": answer,
         "extracted_answer": extracted, "correct_answer": gold, "correct": correct,
         "completion_tokens": think + len(answer.split()) if total is None else total,
         "thinking_tokens": think}
    if finish is not None:
        r["finish_reason"] = finish
    return r


def write_cell(root, rel, rounds, config):
    d = root / rel
    d.mkdir(parents=True, exist_ok=True)
    for rnd, results in rounds.items():
        (d / f"round-{rnd}_results.json").write_text(json.dumps({"config": config, "results": results}))


def full_rounds(**rec_over):
    return {rnd: {f"question_{q}": rec(q, **rec_over) for q in (1, 2)} for rnd in (1, 2)}


MANIFEST = {
    "hf": {"repo": "x/y", "repo_type": "dataset", "revision": "abc"},
    "sources": [{"prefix": "_smoke/", "skip": True},
                {"prefix": "legacy/logs_new/", "run_id": "phase1"},
                {"prefix": "", "models": ["*-fp8"], "run_id": "fp8"},
                {"prefix": "", "run_id": "bf16"}],
    "exclude_cells": [],
    "supersede": [{"run_id": "fp8", "replaces": ["phase1", "bf16"], "benchmarks": ["aime25"]}],
    "prompt_aliases": {"Predicted": "Predicted_Optimal"},
    "prompts": ["Baseline"],
    "benchmarks": {"aime25": {"questions": 2, "samples": 2},
                   "bullshit_bench": {"questions": 1, "samples": 1, "judged": True}},
    "models": {
        "qwen3-8b-gguf": {"base_model": "qwen3-8b", "backend": "llama.cpp", "quantization": "Q8_0", "tokenizer": "t"},
        "qwen3-8b": {"base_model": "qwen3-8b", "backend": "vllm", "quantization": "bf16", "tokenizer": "t"},
        "qwen3-8b-fp8": {"base_model": "qwen3-8b", "backend": "vllm", "quantization": "FP8", "tokenizer": "t"},
    },
    "checks": {"token_sum_abs_tolerance": 10, "token_sum_rel_tolerance": 0.005},
}


def good_snapshot(root):
    write_cell(root, "legacy/logs_new/aime25/qwen3-8b-gguf/Baseline", full_rounds(), cfg())
    bb = {1: {"question_1": {"id": "bb-1", "question": "Nonsense?", "thinking": words(30),
                             "raw_answer": "That premise is wrong.", "score": 2, "correct": True,
                             "completion_tokens": 34, "thinking_tokens": 30, "finish_reason": "stop"}}}
    write_cell(root, "bullshit_bench/qwen3-8b/Baseline", bb, cfg(model="Qwen/Qwen3-8B", engine="vllm"))
    (root / "_smoke").mkdir()
    (root / "_smoke" / "note.txt").write_text("ignored")


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "snap"
        self.out = Path(self.tmp.name) / "out"
        self.root.mkdir()
        self.manifest = copy.deepcopy(MANIFEST)

    def tearDown(self):
        self.tmp.cleanup()

    def build(self):
        nt.build(self.manifest, self.root, self.out, WordCounter())
        with open(self.out / "v1_clean.jsonl") as f:
            return [json.loads(l) for l in f]

    def verify(self):
        rows = self.build()
        issues = vt.verify(self.manifest, self.out)
        return rows, issues

    @staticmethod
    def checks(issues, action="rerun"):
        return {i["check"] for i in issues if i["action"] == action}


class TestNormalize(Base):
    def test_rows_have_exactly_the_spec_fields(self):
        good_snapshot(self.root)
        rows, issues = self.verify()
        self.assertEqual(issues, [])
        self.assertEqual(len(rows), 5)
        for r in rows:
            self.assertEqual(tuple(r), nt.SPEC_FIELDS)
        r = next(x for x in rows if x["question_id"] == "aime25_1" and x["sample_idx"] == 1)
        self.assertEqual((r["run_id"], r["model_id"], r["backend"], r["quantization"], r["prompt_id"]),
                         ("phase1", "qwen3-8b-gguf", "llama.cpp", "Q8_0", "Baseline"))
        self.assertEqual((r["thinking_tokens"], r["answer_tokens"], r["total_output_tokens"]), (10, 4, 14))
        self.assertEqual((r["max_tokens_configured"], r["finish_reason"], r["hit_token_cap"]), (25000, "stop", False))
        self.assertEqual((r["extracted_answer"], r["gold_answer"], r["is_correct"], r["judge_score"]),
                         ("70", "70", True, None))                     # AIME gold "070" -> "70"
        bb = next(x for x in rows if x["benchmark"] == "bullshit_bench")
        self.assertEqual((bb["run_id"], bb["judge_score"], bb["is_correct"], bb["gold_answer"]), ("bf16", 2, True, None))

    def test_finish_reason_rebuilt_only_for_runs_without_budget(self):
        old = cfg()
        del old["enforce_thinking_budget"]                           # one 25k request
        rounds = {1: {"question_1": rec(1, think=25000, answer="", total=25000, finish=None, extracted=None),
                      "question_2": rec(2, think=900, total=950, finish=None)}}
        write_cell(self.root, "legacy/logs_new/aime25/qwen3-8b-gguf/Baseline", rounds, old)
        rows = {r["question_id"]: r for r in self.build()}
        self.assertEqual((rows["aime25_1"]["finish_reason"], rows["aime25_1"]["hit_token_cap"]), ("length", True))
        self.assertEqual((rows["aime25_2"]["finish_reason"], rows["aime25_2"]["hit_token_cap"]), ("stop", False))

        write_cell(self.root, "legacy/logs_new/aime25/qwen3-8b-gguf/Baseline",
                   {1: {"question_1": rec(1)}}, cfg(enable_thinking=False))      # no-thinking run
        self.assertEqual(self.build()[0]["max_tokens_configured"], 25000)    # same total cap

        write_cell(self.root, "legacy/logs_new/aime25/qwen3-8b-gguf/Baseline",
                   {1: {"question_1": rec(1, finish=None, total=None)}}, cfg())   # budget run, dropped stream
        row = self.build()[0]
        self.assertIsNone(row["finish_reason"])
        self.assertIsNone(row["hit_token_cap"])

    def test_filter_by_model_and_benchmark(self):
        good_snapshot(self.root)
        nt.build(self.manifest, self.root, self.out, WordCounter(), benchmarks=["aime25"], models=["qwen3-8b*"])
        with open(self.out / "v1_clean.jsonl") as f:
            rows = [json.loads(l) for l in f]
        self.assertEqual({(r["model_id"], r["benchmark"]) for r in rows}, {("qwen3-8b-gguf", "aime25")})
        self.assertEqual(len(rows), 4)

    def test_supersede_and_exclude(self):
        good_snapshot(self.root)
        self.manifest["prompts"] = ["Baseline", "Threat"]
        write_cell(self.root, "legacy/logs_new/aime25/qwen3-8b-gguf/Threat", full_rounds(), cfg())
        write_cell(self.root, "aime25/qwen3-8b-fp8/Threat", full_rounds(), cfg(model="Qwen/Qwen3-8B-FP8"))
        self.manifest["exclude_cells"] = [{"cell": "bf16/*", "reason": "test"}]
        self.manifest["benchmarks"].pop("bullshit_bench")
        rows = self.build()
        cells = {(r["run_id"], r["model_id"], r["prompt_id"]) for r in rows}
        self.assertEqual(cells, {("phase1", "qwen3-8b-gguf", "Baseline"), ("fp8", "qwen3-8b-fp8", "Threat")})
        info = json.loads((self.out / "v1_build_info.json").read_text())
        self.assertEqual({e["reason"] for e in info["left_out"]}, {"superseded by fp8", "test"})


class TestVerify(Base):
    def test_duplicate_key_and_counts(self):
        good_snapshot(self.root)
        # the same model folder in two runs -> duplicate keys; and a missing question
        write_cell(self.root, "aime25/qwen3-8b-gguf/Baseline", full_rounds(), cfg())
        p = self.root / "legacy/logs_new/aime25/qwen3-8b-gguf/Baseline/round-2_results.json"
        d = json.loads(p.read_text())
        del d["results"]["question_2"]
        p.write_text(json.dumps(d))
        _, issues = self.verify()
        self.assertIn("duplicate_key", self.checks(issues))
        self.assertIn("count", self.checks(issues))

    def test_missing_prompt_counts_as_zero_rows(self):
        good_snapshot(self.root)
        self.manifest["prompts"] = ["Baseline", "Threat"]
        _, issues = self.verify()
        scopes = {i["scope"] for i in issues if i["check"] == "count"}
        self.assertIn("qwen3-8b-gguf/aime25/Threat", scopes)

    def test_missing_fields_token_sum_and_gold(self):
        good_snapshot(self.root)
        p = self.root / "legacy/logs_new/aime25/qwen3-8b-gguf/Baseline/round-1_results.json"
        d = json.loads(p.read_text())
        d["results"]["question_1"]["thinking"] = None
        del d["results"]["question_1"]["finish_reason"]
        d["results"]["question_2"]["completion_tokens"] = 500       # token sum off by far more than 10
        p.write_text(json.dumps(d))
        write_cell(self.root, "aime25/qwen3-8b/Baseline", full_rounds(gold="71"),
                   cfg(model="Qwen/Qwen3-8B", engine="vllm"))       # gold differs -> order changed
        self.manifest["models"].pop("qwen3-8b")                     # and an unknown model
        _, issues = self.verify()
        self.assertTrue({"missing_thinking_text", "missing_finish_reason", "missing_metadata",
                         "gold_mismatch"} <= self.checks(issues))
        self.assertEqual(self.checks(issues, "review"), {"token_sum"})
        self.assertTrue((self.out / "rerun_list.csv").read_text().startswith("check,action,scope,detail,rows"))
        self.assertIn("FAIL", (self.out / "verify_report.md").read_text())


if __name__ == "__main__":
    unittest.main()
