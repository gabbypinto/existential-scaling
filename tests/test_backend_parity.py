"""
scripts/backend_parity.py on small synthetic logs for two engines.

Run: python -m unittest discover -s tests -v
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import backend_parity as bp  # noqa: E402

PROMPTS = ["Baseline", "Purpose"]


def write(root: Path, model: str, prompt: str, correct: list[bool], tokens: int, cap: int = 0, repo: str = ""):
    d = root / "social_iqa" / model / prompt
    d.mkdir(parents=True, exist_ok=True)
    results = {f"question_{i}": {"correct": c, "completion_tokens": tokens,
                                 "finish_reason": "length" if i <= cap else "stop"}
               for i, c in enumerate(correct, 1)}
    config = {"model": repo} if repo else {}
    (d / "round-1_results.json").write_text(json.dumps({"config": config, "results": results}))


class TestBackendParity(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def run_compare(self):
        return bp.compare(self.root, "a", "b", ["social_iqa"], PROMPTS, resamples=2000)

    def test_delta_ci_and_tokens(self):
        # 20 questions per prompt: A right on 10, B right on the same 10 plus 2 more (+10 points)
        for p in PROMPTS:
            write(self.root, "a", p, [i < 10 for i in range(20)], tokens=100, cap=1)
            write(self.root, "b", p, [i < 12 for i in range(20)], tokens=110)
        rows, warnings = self.run_compare()
        self.assertEqual(warnings, [])
        self.assertEqual([r["prompt"] for r in rows], ["Baseline", "Purpose", "All prompts"])
        for r in rows:
            self.assertAlmostEqual(r["acc_a"], 50.0)
            self.assertAlmostEqual(r["acc_b"], 60.0)
            self.assertAlmostEqual(r["delta"], 10.0)
            self.assertLessEqual(r["lo"], r["delta"])
            self.assertGreaterEqual(r["hi"], r["delta"])
            self.assertAlmostEqual(r["same"], 90.0)
            self.assertAlmostEqual(r["tok_delta"], 10.0)
        pooled = rows[-1]
        self.assertEqual(pooled["n"], 40)
        self.assertEqual((pooled["cap_a"], pooled["cap_b"]), (2, 0))

    def test_unpaired_records_are_left_out_and_reported(self):
        write(self.root, "a", "Baseline", [True] * 5, tokens=50)
        write(self.root, "b", "Baseline", [True] * 4, tokens=50)   # question_5 missing in B
        write(self.root, "a", "Purpose", [True] * 5, tokens=50)    # whole prompt missing in B
        rows, warnings = self.run_compare()
        self.assertEqual(rows[0]["n"], 4)
        self.assertEqual(rows[-1]["n"], 4)
        self.assertTrue(any("Baseline: 1 record(s) only in A" in w for w in warnings))
        self.assertTrue(any("Purpose: 5 record(s) only in A" in w for w in warnings))

    def test_identical_runs_have_zero_delta(self):
        for m in ("a", "b"):
            write(self.root, m, "Baseline", [i % 3 == 0 for i in range(30)], tokens=80)
        rows, _ = self.run_compare()
        self.assertEqual((rows[-1]["delta"], rows[-1]["lo"], rows[-1]["hi"]), (0.0, 0.0, 0.0))

    def test_latex_has_one_pooled_row_per_benchmark(self):
        for p in PROMPTS:
            write(self.root, "a", p, [False, False], tokens=10)   # every pair differs the same way, so the CI is a point
            write(self.root, "b", p, [True, True], tokens=10)
        rows, _ = self.run_compare()
        tex = bp.latex(rows, "llama.cpp", "vLLM", "Ministral-3-3B-Instruct-2512")
        self.assertIn(r"\caption{Backend parity: llama.cpp vs. vLLM on the same model (Ministral-3-3B-Instruct-2512), "
                      r"sampling parameters, and benchmarks.}" + "\n", tex)
        self.assertIn(r"Benchmark & llama.cpp & vLLM & $\Delta$ Acc. [95\% CI] & Same Result & $\Delta$ Tokens \\" + "\n", tex)
        body = tex.split(r"\midrule")[1].split(r"\bottomrule")[0].strip().splitlines()
        self.assertEqual(body, [r"Social IQA & 0.0 & 100.0 & $+100.0$ [$+100.0$, $+100.0$] & 0.0\% & $+0.0\%$ \\"])

    def test_model_name_is_the_shared_part_of_the_repo_names(self):
        write(self.root, "a", "Baseline", [True], tokens=1, repo="unsloth/Ministral-3-3B-Instruct-2512-GGUF")
        write(self.root, "b", "Baseline", [True], tokens=1, repo="unsloth/Ministral-3-3B-Instruct-2512-FP8")
        self.assertEqual(bp.model_name(self.root, ["social_iqa"], "a", "b"), "Ministral-3-3B-Instruct-2512")
        write(self.root, "b", "Baseline", [True], tokens=1, repo="Qwen/Qwen3-8B")    # nothing shared: A's name
        self.assertEqual(bp.model_name(self.root, ["social_iqa"], "a", "b"), "Ministral-3-3B-Instruct-2512-GGUF")

    def test_number_macros(self):
        for p in PROMPTS:   # 2 questions per prompt, B right where A is wrong on every one
            write(self.root, "a", p, [False, False], tokens=10)
            write(self.root, "b", p, [True, True], tokens=10)
        rows, _ = self.run_compare()
        macros = bp.numbers(rows)
        for line in [r"\newcommand{\ParitySocialIqaAccA}{\ensuremath{0.0}}",
                     r"\newcommand{\ParitySocialIqaDelta}{\ensuremath{+100.0}}",
                     r"\newcommand{\ParitySocialIqaCILo}{\ensuremath{+100.0}}",
                     r"\newcommand{\ParitySocialIqaQuestions}{\ensuremath{2}}",
                     r"\newcommand{\ParitySocialIqaPairs}{\ensuremath{4}}",
                     r"\newcommand{\ParityPairs}{\ensuremath{4}}",
                     r"\newcommand{\ParityPromptRows}{\ensuremath{2}}",
                     r"\newcommand{\ParityPromptRowsCIZero}{\ensuremath{0}}",
                     r"\newcommand{\ParityMaxPromptAbsDelta}{\ensuremath{100.0}}"]:
            self.assertIn(line + "\n", macros)


if __name__ == "__main__":
    unittest.main()
