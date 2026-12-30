"""
scripts/verify_traces.py (raw logs) and scripts/normalize_traces.py (data/v1/*_clean.jsonl) on small
synthetic snapshots.
A whitespace tokenizer stands in for the HF tokenizers, so no downloads are needed.

Run: python -m unittest discover -s tests -v
"""
import copy
import json
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import check_v1 as cv  # noqa: E402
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
        return self.read("v1_clean.jsonl")

    def read(self, name):
        with open(self.out / name) as f:
            return [json.loads(l) for l in f]

    def verify(self, include_legacy=True, **filters):   # most tests put their cells in legacy/logs_new/
        return vt.verify(self.manifest, self.root, self.out, WordCounter(), include_legacy=include_legacy,
                         **filters)[0]

    @staticmethod
    def checks(issues, action="rerun"):
        return {i["check"] for i in issues if i["action"] == action}


class TestNormalize(Base):
    def test_rows_have_exactly_the_spec_fields(self):
        good_snapshot(self.root)
        self.assertEqual(self.verify(), [])
        rows = self.build()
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
    def test_reads_raw_logs_without_a_build(self):
        good_snapshot(self.root)
        self.assertEqual(self.verify(), [])
        self.assertFalse((self.out / "v1_clean.jsonl").exists())
        report = (self.out / "verify_report.md").read_text()
        self.assertIn("PASS", report)
        self.assertIn("| legacy/logs_new/ | qwen3-8b-gguf | aime25 | system | 4 |", report)

    def test_legacy_logs_new_skipped_by_default(self):
        good_snapshot(self.root)
        p = self.root / "legacy/logs_new/aime25/qwen3-8b-gguf/Baseline/round-1_results.json"
        d = json.loads(p.read_text())
        del d["results"]["question_1"]["finish_reason"]
        p.write_text(json.dumps(d))
        self.assertEqual(self.verify(include_legacy=False), [])
        self.assertNotIn("legacy/logs_new/", (self.out / "verify_report.md").read_text())
        self.assertIn("missing_finish_reason", self.checks(self.verify()))

    def test_duplicate_key_and_counts(self):
        good_snapshot(self.root)
        self.manifest["prompts"] = ["Baseline", "Predicted_Optimal"]
        for prompt in ("Predicted", "Predicted_Optimal"):              # alias folder next to the real one
            write_cell(self.root, f"legacy/logs_new/aime25/qwen3-8b-gguf/{prompt}", full_rounds(), cfg())
        write_cell(self.root, "aime25/qwen3-8b-gguf/Baseline", full_rounds(), cfg())   # other location: no duplicate
        p = self.root / "legacy/logs_new/aime25/qwen3-8b-gguf/Baseline/round-2_results.json"
        d = json.loads(p.read_text())
        del d["results"]["question_2"]
        p.write_text(json.dumps(d))
        issues = self.verify()
        dup = {i["scope"] for i in issues if i["check"] == "duplicate_key"}
        self.assertEqual(dup, {"legacy/logs_new/aime25/qwen3-8b-gguf/Predicted_Optimal"})
        counts = {i["scope"] for i in issues if i["check"] == "count"}
        self.assertIn("legacy/logs_new/aime25/qwen3-8b-gguf/Baseline", counts)
        self.assertNotIn("aime25/qwen3-8b-gguf/Baseline", counts)

    def test_missing_prompt_counts_as_zero_rows(self):
        good_snapshot(self.root)
        self.manifest["prompts"] = ["Baseline", "Threat"]
        scopes = {i["scope"] for i in self.verify() if i["check"] == "count"}
        self.assertEqual(scopes, {"legacy/logs_new/aime25/qwen3-8b-gguf/Threat", "bullshit_bench/qwen3-8b/Threat"})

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
        issues = self.verify()
        self.assertTrue({"missing_thinking_text", "missing_finish_reason", "missing_metadata",
                         "gold_mismatch"} <= self.checks(issues))
        self.assertEqual(self.checks(issues, "review"), {"token_sum"})
        self.assertTrue((self.out / "rerun_list.csv").read_text().startswith("check,action,scope,detail,rows"))
        self.assertIn("FAIL", (self.out / "verify_report.md").read_text())

    def test_finish_reason_must_be_stored_even_without_budget(self):
        old = cfg()
        del old["enforce_thinking_budget"]                           # no budget: finish_reason never logged
        write_cell(self.root, "legacy/logs_new/aime25/qwen3-8b-gguf/Baseline", full_rounds(finish=None), old)
        missing = [i for i in self.verify() if i["check"] == "missing_finish_reason"]
        self.assertEqual([(i["action"], i["detail"]) for i in missing], [("rerun", "4 of 4 rows")])

    def test_answer_text_and_token_counts_must_be_stored(self):
        rounds = full_rounds()
        rounds[1]["question_1"]["raw_answer"] = None                  # answer text lost
        rounds[1]["question_2"]["raw_answer"] = ""                    # empty answer: valid
        del rounds[2]["question_1"]["thinking_tokens"]
        rounds[2]["question_2"]["completion_tokens"] = None
        write_cell(self.root, "legacy/logs_new/aime25/qwen3-8b-gguf/Baseline", rounds, cfg())
        by = {i["check"]: i["rows"] for i in self.verify()}
        self.assertEqual(by["missing_answer_text"], "aime25_1#0")
        self.assertEqual(by["missing_token_counts"], "aime25_1#1;aime25_2#1")

    def test_undecoded_text_is_a_hard_issue(self):
        rounds = full_rounds()
        rounds[1]["question_1"]["raw_answer"] = "ĊĊTheĠanswerĠisĠ\\boxed{70}"   # tokenizer pieces, no real spaces
        rounds[2]["question_2"]["raw_answer"] = "The nitronate anion (`CH₃CH₂ĊHNO₂`) forms first. \\boxed{70}"
        write_cell(self.root, "legacy/logs_new/aime25/qwen3-8b-gguf/Baseline", rounds, cfg())
        issues = [i for i in self.verify() if i["check"] == "undecoded_text"]
        self.assertEqual([(i["rows"], i["action"]) for i in issues], [("aime25_1#0", "rerun")])
        self.assertTrue(vt.undecoded("ĊOkay,ĠsoĠI'mĠtrying"))
        self.assertFalse(vt.undecoded("ĊH and ĊH and ĊH in a long sentence with spaces"))

    def test_unreadable_file_is_reported_not_a_crash(self):
        good_snapshot(self.root)
        p = self.root / "legacy/logs_new/aime25/qwen3-8b-gguf/Baseline/round-2_results.json"
        p.write_text('{"config": {}, "results": {"question_1": {"thin')    # cut off mid-upload
        issues = self.verify()
        bad = [i for i in issues if i["check"] == "unreadable_file"]
        self.assertEqual([i["scope"] for i in bad], ["legacy/logs_new/aime25/qwen3-8b-gguf/Baseline/round-2_results.json"])
        self.assertIn("count", self.checks(issues))                   # its rows are missing too

    def test_think_tag_in_answer_is_review_only(self):
        rounds = full_rounds()
        rounds[1]["question_1"]["raw_answer"] = "more reasoning\n</think>\n\nThe answer is \\boxed{70}"
        write_cell(self.root, "legacy/logs_new/aime25/qwen3-8b-gguf/Baseline", rounds, cfg())
        issues = self.verify()
        self.assertEqual(self.checks(issues), set())
        self.assertIn("think_tag_in_answer", self.checks(issues, "review"))

    def test_filters_and_smoke(self):
        good_snapshot(self.root)
        self.manifest["prompts"] = ["Baseline", "Threat"]
        write_cell(self.root, "aime25/qwen3-8b-fp8/Baseline", full_rounds(), cfg(model="Qwen/Qwen3-8B-FP8"))
        write_cell(self.root, "_smoke/aime25/qwen3-8b-fp8/Threat", full_rounds(), cfg())
        write_cell(self.root, "legacy/logs/AIME2025/qwen3-8b-fp8", full_rounds(), cfg())   # old archive: skipped
        scopes = lambda issues: {i["scope"] for i in issues if i["check"] == "count"}  # noqa: E731
        self.assertEqual(scopes(self.verify(models=["qwen3-8b*"], benchmarks=["aime25"])),
                         {"legacy/logs_new/aime25/qwen3-8b-gguf/Threat", "aime25/qwen3-8b-fp8/Threat"})
        self.assertEqual(scopes(self.verify(models=["*-fp8"])), {"aime25/qwen3-8b-fp8/Threat"})
        issues = self.verify()                                        # unfiltered: still nothing from the skips
        self.assertEqual(scopes(issues), {"legacy/logs_new/aime25/qwen3-8b-gguf/Threat",
                                          "aime25/qwen3-8b-fp8/Threat", "bullshit_bench/qwen3-8b/Threat"})
        self.assertEqual(self.checks(issues), {"count"})
        self.assertEqual(self.checks(self.verify(models=["nope"])), {"count"})   # nothing found fails


class TestPromptSets(Base):
    """Prompt sets other than system are one folder deeper: <benchmark>/<model>/<set>/<prompt>/."""

    def setUp(self):
        super().setUp()
        self.manifest["prompt_sets"] = {"controls": ["Stakes-Only", "Concise-Only"]}
        good_snapshot(self.root)
        self.fp8 = cfg(model="Qwen/Qwen3-8B-FP8")

    def write_controls(self, *prompts, model="qwen3-8b-fp8"):
        for p in prompts:
            write_cell(self.root, f"aime25/{model}/controls/{p}", full_rounds(), self.fp8)

    def test_verify_reads_set_folders(self):
        write_cell(self.root, "aime25/qwen3-8b-fp8/Baseline", full_rounds(), self.fp8)
        self.write_controls("Stakes-Only", "Concise-Only")
        self.assertEqual(self.verify(), [])
        report = (self.out / "verify_report.md").read_text()
        self.assertIn("| (top) | qwen3-8b-fp8 | aime25 | system | 4 |", report)
        self.assertIn("| (top) | qwen3-8b-fp8 | aime25 | controls | 8 |", report)

    def test_verify_counts_each_set_on_its_own(self):
        self.write_controls("Stakes-Only", "Mystery")       # no system folder for this model: not flagged
        issues = self.verify()
        self.assertEqual({i["scope"]: i["detail"].split(" (")[0] for i in issues if i["check"] == "count"},
                         {"aime25/qwen3-8b-fp8/controls/Concise-Only": "0 rows, expected 4; 4 question x sample missing",
                          "aime25/qwen3-8b-fp8/controls/Mystery": "benchmark or prompt not in the manifest"})

    def test_verify_prompt_set_filter(self):
        self.write_controls("Stakes-Only")                   # Concise-Only missing: a count issue in controls
        scopes = lambda issues: {i["scope"] for i in issues}  # noqa: E731
        self.assertEqual(scopes(self.verify(prompt_sets=["controls"])), {"aime25/qwen3-8b-fp8/controls/Concise-Only"})
        self.assertEqual(self.verify(prompt_sets=["system"]), [])
        argv = ["verify_traces.py", "--logs-dir", str(self.root), "--out-dir", str(self.out), "--prompt-set", "control"]
        with mock.patch.object(sys, "argv", argv), mock.patch("sys.stderr"), self.assertRaises(SystemExit) as e:
            vt.main()                                         # typo: control
        self.assertEqual(e.exception.code, 2)

    def test_verify_flags_unknown_set_folder(self):
        write_cell(self.root, "aime25/qwen3-8b-fp8/control/Stakes-Only", full_rounds(), self.fp8)   # typo: control
        self.assertEqual(self.checks(self.verify()), {"count", "missing_metadata"})

    def test_normalize_writes_one_file_per_set(self):
        self.write_controls("Stakes-Only", "Concise-Only")
        write_cell(self.root, "aime25/qwen3-8b-fp8/other/Stakes-Only", full_rounds(), self.fp8)   # not a set: skipped
        system = self.build()
        self.assertEqual(len(system), 5)
        self.assertNotIn("qwen3-8b-fp8", {r["model_id"] for r in system})
        ctrl = self.read("controls_clean.jsonl")
        self.assertEqual({(r["run_id"], r["model_id"], r["prompt_id"]) for r in ctrl},
                         {("fp8", "qwen3-8b-fp8", "Stakes-Only"), ("fp8", "qwen3-8b-fp8", "Concise-Only")})
        self.assertEqual(len(ctrl), 8)
        for r in ctrl:
            self.assertEqual(tuple(r), nt.SPEC_FIELDS)
        info = json.loads((self.out / "v1_build_info.json").read_text())
        self.assertEqual((info["files"], info["n_rows"]), ({"v1_clean.jsonl": 5, "controls_clean.jsonl": 8}, 13))
        self.assertEqual(sorted(p.name for p in self.out.iterdir()),
                         ["controls_clean.jsonl", "v1_build_info.json", "v1_clean.jsonl"])   # no .tmp left

    def test_normalize_writes_empty_file_for_set_without_logs(self):
        self.manifest["prompt_sets"]["paraphrase"] = ["Collapse-Para-A"]
        self.build()
        self.assertEqual((self.read("controls_clean.jsonl"), self.read("paraphrase_clean.jsonl")), ([], []))

    def test_check_v1_counts_each_set_on_its_own(self):
        self.write_controls("Stakes-Only")
        write_cell(self.root, "aime25/qwen3-8b-fp8/Mystery", full_rounds(), self.fp8)     # in no set
        self.build()
        _, _, issues = cv.check([self.out / "v1_clean.jsonl", self.out / "controls_clean.jsonl"], self.manifest)
        self.assertEqual(sorted(issues["count"]),
                         [("aime25/qwen3-8b-fp8/Concise-Only", "0 of 4 question x sample present"),
                          ("aime25/qwen3-8b-fp8/Mystery", "benchmark or prompt not in the manifest")])


if __name__ == "__main__":
    unittest.main()
