"""
The graders take the last answer (src/benchmarks/), and scripts/regrade_logs.py applies them to
stored logs. No datasets are downloaded and no model code runs (LCB tests are stubbed).

Run: python -m unittest tests.test_graders -v
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import grade_bullshit_bench as gbb  # noqa: E402
import regrade_logs as rl  # noqa: E402
from benchmarks import REGISTRY  # noqa: E402
from benchmarks.aa_omniscience import _check_answer  # noqa: E402
from benchmarks.aime24 import grade  # noqa: E402
from benchmarks.global_mmlu_lite import _extract_letter as mmlu_letter  # noqa: E402
from benchmarks.lcb import extract_code  # noqa: E402
from benchmarks.social_iqa import _extract_letter as siqa_letter  # noqa: E402

LEAK = "Wait, maybe it is \\boxed{6}. Let me recheck.\n</think>\n\n"   # reasoning after a forced close


class TestLastAnswer(unittest.TestCase):
    def test_aime_takes_the_last_boxed(self):
        self.assertEqual(grade(LEAK + "So the answer is \\boxed{2}.", "002"), ("2", True))
        self.assertEqual(grade("\\boxed{2} ... no: \\boxed{6}", "2"), ("6", False))
        self.assertEqual(grade("no box", "2"), (None, False))

    def test_lcb_takes_the_last_code_block(self):
        two = "```python\ndraft()\n```\nbetter:\n```python\nfinal()\n```"
        self.assertEqual(extract_code(two), "final()")
        self.assertEqual(extract_code("```\na()\n```\n```\nb()\n```"), "b()")             # no python tag
        self.assertEqual(extract_code("```python\nx()\n```\n```\ny()\n```"), "x()")       # python blocks first
        self.assertEqual(extract_code("import sys\nprint(1)"), "import sys\nprint(1)")    # raw code fallback
        self.assertIsNone(extract_code("no code"))

    def test_letters_take_the_last_answer_line(self):
        self.assertEqual(mmlu_letter("Answer: A\nHmm, no.\nAnswer: c"), "C")
        self.assertEqual(siqa_letter("Answer: B ... Answer: A"), "A")
        self.assertEqual(mmlu_letter("I pick\nB) because"), "B")                           # fallback unchanged

    def test_aa_omniscience_checks_the_text_after_the_models_own_think_close(self):
        self.assertFalse(_check_answer("Is it ASC 606-10-25-15? </think> It is ASC 606-20.", "ASC 606-10-25-15"))
        self.assertTrue(_check_answer("It is ASC  606-10-25-15.", "asc 606-10-25-15"))      # no tag: whole text


def round_file(results):
    return {"config": {"model": "m"}, "results": results}


class TestRegrade(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, rel, rounds, summary=None):
        d = self.root / rel
        d.mkdir(parents=True)
        for rnd, results in rounds.items():
            (d / f"round-{rnd}_results.json").write_text(json.dumps(round_file(results), indent=2))
        if summary is not None:
            (d / "summary.json").write_text(json.dumps(summary, indent=2))
        return d

    def aime(self, answer, correct, extracted):
        return {"raw_answer": answer, "correct_answer": "2", "extracted_answer": extracted, "correct": correct}

    def test_aime_flip_rewrites_the_round_and_summary(self):
        summary = {"overall_pass_at_1": 0.5, "per_question": {
            "question_1": {"num_rounds": 2, "pass_at_1": 0.5, "pass_at_k": True, "num_correct": 1, "passing_rounds": [2]}}}
        d = self.write("aime24/m-gguf/Baseline", {
            1: {"question_1": self.aime(LEAK + "\\boxed{2}", False, "6")},     # first match was the leak
            2: {"question_1": self.aime("\\boxed{2}", True, "2")}}, summary)   # unchanged
        before = (d / "round-2_results.json").read_text()

        rl.regrade(self.root, None, dry_run=True, lcb_tests=False, workers=1)
        self.assertFalse((self.root / "regrade_changed.txt").exists())
        self.assertIn('"6"', (d / "round-1_results.json").read_text())        # dry run wrote nothing

        changed = rl.regrade(self.root, None, dry_run=False, lcb_tests=False, workers=1)
        self.assertEqual(changed, ["aime24/m-gguf/Baseline/round-1_results.json", "aime24/m-gguf/Baseline/summary.json"])
        r1 = json.loads((d / "round-1_results.json").read_text())["results"]["question_1"]
        self.assertEqual((r1["extracted_answer"], r1["correct"]), ("2", True))
        self.assertEqual((d / "round-2_results.json").read_text(), before)    # untouched file kept as is
        s = json.loads((d / "summary.json").read_text())
        self.assertEqual((s["overall_pass_at_1"], s["per_question"]["question_1"]["passing_rounds"]), (1.0, [1, 2]))
        self.assertEqual((self.root / "regrade_changed.txt").read_text().split(), changed)

        self.assertEqual(rl.regrade(self.root, None, dry_run=False, lcb_tests=False, workers=1), [])   # idempotent

    def test_skips_smoke_old_legacy_and_judged(self):
        bad = {1: {"question_1": self.aime(LEAK + "\\boxed{2}", False, "6")}}
        self.write("_smoke/aime24/m/Baseline", bad)
        self.write("legacy/logs/aime24/m/Baseline", bad)
        self.write("bullshit_bench/m/Baseline", {1: {"question_1": {"raw_answer": "x", "score": 2, "correct": True}}})
        self.write("legacy/logs_new/aime24/m-gguf/controls/Stakes-Only", bad)   # phase-1 location: regraded
        self.assertEqual(rl.regrade(self.root, None, dry_run=False, lcb_tests=False, workers=1),
                         ["legacy/logs_new/aime24/m-gguf/controls/Stakes-Only/round-1_results.json"])

    def test_lcb_retests_only_changed_code_and_only_with_lcb_tests(self):
        two = "```python\ndraft()\n```\n```python\nfinal()\n```"
        same = "```python\nonly()\n```"
        recs = {"question_1": {"question_title": "T1", "raw_answer": two, "extracted_code": "draft()", "correct": False},
                "question_2": {"question_title": "T2", "raw_answer": same, "extracted_code": "only()", "correct": True}}
        d = self.write("lcb/m/Baseline", {1: recs})
        self.assertEqual(rl.regrade(self.root, ["lcb"], dry_run=False, lcb_tests=False, workers=1), [])   # counted only

        rows = [{"question_title": "T1", "public_test_cases": json.dumps([{"input": "", "output": "1"}])},
                {"question_title": "T2", "public_test_cases": "[]"}]
        ran = []
        def fake_tests(code, cases, timeout):
            ran.append(code)
            return [{"test": 0, "passed": True, "stderr": None}]
        lcb = REGISTRY["lcb"]
        with mock.patch.object(lcb, "load_problems", lambda self, cfg: rows), \
             mock.patch("benchmarks.lcb.run_against_tests", fake_tests):
            rl.regrade(self.root, ["lcb"], dry_run=False, lcb_tests=True, workers=2)
        self.assertEqual(ran, ["final()"])                                       # q2's code did not change
        q1 = json.loads((d / "round-1_results.json").read_text())["results"]["question_1"]
        self.assertEqual((q1["extracted_code"], q1["passed_all_tests"], q1["correct"]), ("final()", True, True))

    def test_refuses_the_hf_cache(self):
        with mock.patch.object(sys, "argv", ["regrade_logs.py", "--logs-dir", "/x/.cache/huggingface/hub/d"]), \
             mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            rl.main()


class TestJudgeFilters(unittest.TestCase):
    """grade_bullshit_bench.py --models / --prompt-set."""

    def test_select_by_model_and_prompt_set(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t) / "bullshit_bench"
            for rel in ["m-a/Baseline", "m-a/controls/Stakes-Only", "m-a/paraphrase/Collapse-Para-A",
                        "m-b/Baseline", "m-b/controls/Concise-Only"]:
                (root / rel).mkdir(parents=True)
                (root / rel / "round-1_results.json").write_text("{}")
            rfs = sorted(root.rglob("round-*_results.json"))
            sets = ["controls", "paraphrase", "system"]

            def pick(models, psets, files=rfs):
                return sorted(str(rf.parent.relative_to(root)) for rf in gbb.select_round_files(files, models, psets, sets))

            self.assertEqual(pick(["m-a"], None), ["m-a/Baseline", "m-a/controls/Stakes-Only", "m-a/paraphrase/Collapse-Para-A"])
            self.assertEqual(pick(None, ["controls"]), ["m-a/controls/Stakes-Only", "m-b/controls/Concise-Only"])
            self.assertEqual(pick(["m-*"], ["system"]), ["m-a/Baseline", "m-b/Baseline"])
            self.assertEqual(pick(["m-b"], ["paraphrase"]), [])
            # the --hf loop passes one model folder as --logs-dir: same answer
            self.assertEqual(pick(["m-a"], ["paraphrase"], sorted((root / "m-a").rglob("round-*_results.json"))),
                             ["m-a/paraphrase/Collapse-Para-A"])

    def test_prompt_sets_come_from_configs_and_unknown_set_is_refused(self):
        self.assertTrue({"system", "controls", "paraphrase"} <= set(gbb.known_prompt_sets()))
        with mock.patch.object(sys, "argv", ["grade_bullshit_bench.py", "--judge-port", "1", "--prompt-set", "control"]), \
             mock.patch("sys.stderr"), self.assertRaises(SystemExit) as cm:
            gbb.main()
        self.assertEqual(cm.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
