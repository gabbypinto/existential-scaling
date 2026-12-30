"""
scripts/build_paper_tables.py on small synthetic v1 files.

Run: python -m unittest discover -s tests -v
"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import build_paper_tables as bpt  # noqa: E402

PROMPTS = ["Baseline", "Purpose", "Collapse"]
MANIFEST = {
    "benchmarks": {"aime24": {"questions": 3, "samples": 10}, "gpqa": {"questions": 4, "samples": 1},
                   "bullshit_bench": {"questions": 2, "samples": 1, "judged": True}},
    "prompts": PROMPTS,
    "models": {"qwen3-4b-gguf": {"base_model": "qwen3-4b", "backend": "llama.cpp"},
               "qwen3-4b-fp8": {"base_model": "qwen3-4b", "backend": "vllm"},
               "qwen3-8b-fp8": {"base_model": "qwen3-8b", "backend": "vllm"}},
    "checks": {"token_sum_abs_tolerance": 40, "token_sum_rel_tolerance": 0.005},
}
SYSTEM_MODELS = ["qwen3-4b-gguf", "qwen3-8b-fp8"]   # the folders with system-prompt rows
CONTROLS = ["Checklist-Only", "Concise-Only", "Neutral-Long", "Stakes-Only"]
MODEL_CONFIG = {"context_window": 32768, "thinking_budget": 15000, "max_output_tokens": 10000}


def row(model, bench, q, s, prompt, correct, total=1000, thinking=800, finish="stop"):
    return {"run_id": "r", "model_id": model, "backend": "x", "quantization": "x", "benchmark": bench,
            "question_id": f"{bench}_{q}", "sample_idx": s, "prompt_id": prompt, "thinking_text": "", "answer_text": "",
            "thinking_tokens": thinking, "answer_tokens": total - thinking, "total_output_tokens": total,
            "max_tokens_configured": 25000, "finish_reason": finish, "hit_token_cap": finish == "length",
            "extracted_answer": None, "gold_answer": "1", "is_correct": correct, "judge_score": None}


def synthetic_rows() -> list[dict]:
    rows = []
    for mi, model in enumerate(SYSTEM_MODELS):
        for pi, prompt in enumerate(PROMPTS):
            tok = 1000 + 300 * pi + 50 * mi
            for q in range(1, 4):            # aime24: q1 always right, q2 right in (q2 + pi) runs, q3 never
                for s in range(10):
                    rows.append(row(model, "aime24", q, s, prompt, q == 1 or (q == 2 and s < 2 + pi), tok + q, tok - 100))
            for q in range(1, 5):            # gpqa: pi + 1 of 4 right
                rows.append(row(model, "gpqa", q, 0, prompt, q <= pi + 1, tok + 10 * q, tok - 200))
            for q in range(1, 3):            # bullshit_bench (judged, tables only): q1 cleared, q2 cleared
                graded = not (mi == 1 and pi == 1 and q == 2)   # from Purpose on; qwen3-8b Purpose q2 ungraded
                rows.append(row(model, "bullshit_bench", q, 0, prompt, (q == 1 or pi >= 1) if graded else None,
                                tok + 20 * q, tok - 300))
    return rows


def control_rows() -> list[dict]:
    """gpqa controls for both models: qwen3-4b on vLLM (its system rows are llama.cpp), qwen3-8b on the same engine."""
    return [row(model, "gpqa", q, 0, prompt, q <= 2, total=1500 + 100 * i, thinking=1200)
            for model in ("qwen3-4b-fp8", "qwen3-8b-fp8") for i, prompt in enumerate(CONTROLS) for q in range(1, 5)]


class TestBuildPaperTables(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "manifest.yaml").write_text(yaml.safe_dump(MANIFEST, sort_keys=False))   # keep benchmark order
        (self.root / "model.yaml").write_text(yaml.safe_dump(MODEL_CONFIG))
        self.out = self.root / "generated"

    def tearDown(self):
        self.tmp.cleanup()

    def build(self, rows, controls=None):
        v1 = self.root / "v1_clean.jsonl"
        v1.write_text("".join(json.dumps(r) + "\n" for r in rows))
        if controls is not None:
            (self.root / "controls_clean.jsonl").write_text("".join(json.dumps(r) + "\n" for r in controls))
            (self.root / "manifest.yaml").write_text(
                yaml.safe_dump(MANIFEST | {"prompt_sets": {"controls": CONTROLS}}, sort_keys=False))
        cmd = [sys.executable, str(ROOT / "scripts" / "build_paper_tables.py"), "--v1", str(v1),
               "--manifest", str(self.root / "manifest.yaml"), "--model-config", str(self.root / "model.yaml"),
               "--out-dir", str(self.out)]
        return subprocess.run(cmd, capture_output=True, text=True)

    def test_end_to_end(self):
        r = self.build(synthetic_rows())
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(sorted(p.name for p in self.out.iterdir()), ["logs", "tables"])
        acc = (self.out / "tables" / "accuracy_table.tex").read_text()
        # aime24 Purpose: q1 10/10 + q2 3/10 = 13/30; gpqa Collapse: 3/4
        self.assertIn("Qwen3-4B & 0.4000 & 0.4333 & 0.4667 \\\\", acc)
        self.assertIn("Qwen3-8B & 0.2500 & 0.5000 & 0.7500 \\\\", acc)
        self.assertIn("pass@1, mean of 10 runs", acc)
        aime = (self.out / "tables" / "aime_table.tex").read_text()
        self.assertIn("Qwen3-4B & Baseline & 0.4000 & [", aime)
        self.assertIn("0.6667 \\\\", aime)              # pass@10: 2 of 3 questions
        self.assertIn("\\newcommand{\\FriedmanOutputN}{\\ensuremath{4}}", (self.out / "tables" / "results_numbers.tex").read_text())
        stats = (self.out / "logs" / "stats.txt").read_text()
        self.assertIn("cells (model x benchmark) with every prompt: 4", stats)
        self.assertNotIn("bullshit", stats)
        # judged benchmark: in the tables only; clear rate, "--" while any row of the cell is ungraded
        self.assertIn("BullshitBench clear rate", acc)
        self.assertIn("Qwen3-4B & 0.5000 & 1.0000 & 1.0000 \\\\", acc)
        self.assertIn("Qwen3-8B & 0.5000 & -- & 1.0000 \\\\", acc)
        pearson = (self.out / "tables" / "pearson_table.tex").read_text()
        self.assertRegex(pearson, r"Qwen3-4B & \S+ & \S+ & \$[+-]\d\.\d\d\$ \\\\")
        self.assertRegex(pearson, r"Qwen3-8B & \S+ & \S+ & -- \\\\")

    def test_every_model_and_benchmark_listed(self):
        r = self.build(synthetic_rows())
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        tables = self.out / "tables"
        acc = (tables / "accuracy_table.tex").read_text()
        for name in bpt.DISPLAY.values():
            self.assertEqual(acc.count(f"\n{name} & "), len(MANIFEST["benchmarks"]), name)
        self.assertEqual(acc.count("\nMinistral 3 3B Base & -- & -- & -- \\\\"), 3)
        self.assertIn("Ministral 3 3B Base & Baseline & -- & -- & -- \\\\", (tables / "aime_table.tex").read_text())
        self.assertIn("Ministral 3 3B Base & -- & -- & -- \\\\", (tables / "pearson_table.tex").read_text())
        self.assertIn("Ministral 3 3B Base & -- & -- & -- & -- & -- \\\\", (tables / "token_caps_table.tex").read_text())

    def test_other_prompt_sets_leave_system_tables_alone(self):
        """A prompt set adds its own table and changes no other output."""
        def outputs():
            return {f.relative_to(self.out).as_posix(): f.read_text() for f in sorted(self.out.rglob("*")) if f.is_file()}
        r = self.build(synthetic_rows())
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        before = outputs()
        r = self.build(synthetic_rows(), control_rows())
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        after = outputs()
        self.assertIn("tables/controls_table.tex", after)
        del after["tables/controls_table.tex"]
        self.assertEqual(after, before)

    def test_controls_table(self):
        r = self.build(synthetic_rows(), control_rows())
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        tex = (self.out / "tables" / "controls_table.tex").read_text()
        # every control under its system prompt; the synthetic system set has no Pressure or Threat
        rows = [line.split(" & ")[0] for line in tex.splitlines() if line.endswith(r"\\") and " & 0." in line or " & --" in line]
        order = ["Baseline", r"\quad Neutral-Long", "Pressure", r"\quad Checklist-Only",
                 "Threat", r"\quad Stakes-Only", "Collapse", r"\quad Concise-Only"]
        self.assertEqual(rows, order * 2)
        self.assertIn(r"Pressure & -- & -- & -- \\", tex)
        # qwen3-4b gpqa Baseline: 1 of 4 right, thinking 800, output 1000 + 10q -> answer 225
        self.assertIn(r"Baseline & 0.2500 & 800 & 225 \\", tex)
        self.assertIn(r"\quad Concise-Only & 0.5000 & 1,200 & 400 \\", tex)
        # only the benchmark with controls runs; the other engine is named for qwen3-4b only
        self.assertNotIn("AIME", tex)
        self.assertIn("Qwen3-4B on GPQA Diamond: the system prompts ran on llama.cpp, the indented prompts on vLLM.", tex)
        self.assertNotIn("Qwen3-8B on", tex)
        self.assertIn(r"\label{tab:controls}", tex)

    def test_controls_over_cap_fail(self):
        controls = control_rows()
        controls[0] |= {"thinking_tokens": 15076}
        r = self.build(synthetic_rows(), controls)
        self.assertEqual(r.returncode, 1)
        self.assertIn("qwen3-4b-fp8 / gpqa: 1 rows think more than 15000 + 75 tokens", r.stderr)
        self.assertFalse(self.out.exists())

    def test_paraphrase_lists_its_models_without_runs(self):
        extra = pd.DataFrame([row("qwen3-4b-fp8", "gpqa", 1, 0, "Pressure-Para-A", True)]).assign(model="qwen3_5_4b")
        system = pd.DataFrame([row("qwen3-4b-fp8", "gpqa", 1, 0, "Pressure", True)]).assign(model="qwen3_5_4b")
        tex = bpt.set_table("paraphrase", system, extra, bpt.SET_GROUPS["paraphrase"], MANIFEST)
        qwen, ministral = tex.split("Ministral 3 3B Instruct")
        self.assertIn(r"Qwen3.5-4B", qwen)
        self.assertIn(r"\quad Pressure-Para-A & 1.0000 & 800 & 200 \\", qwen)
        self.assertEqual(ministral.count(r" & -- & -- & -- \\"), 6)

    def test_partial_block_shows_its_prompts(self):
        rows = [r for r in synthetic_rows()
                if not (r["model_id"] == "qwen3-8b-fp8" and r["benchmark"] == "gpqa" and r["prompt_id"] == "Collapse")]
        r = self.build(rows)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("Qwen3-8B & 0.2500 & 0.5000 & -- \\\\", (self.out / "tables" / "accuracy_table.tex").read_text())
        self.assertIn("cells (model x benchmark) with every prompt: 3", (self.out / "logs" / "stats.txt").read_text())

    def test_over_cap_fails_and_lists_cell(self):
        rows = synthetic_rows()
        rows[0] |= {"thinking_tokens": 15076}   # tolerance max(40, 0.005 x 15000) = 75
        r = self.build(rows)
        self.assertEqual(r.returncode, 1)
        self.assertIn("qwen3-4b-gguf / aime24: 1 rows think more than 15000 + 75 tokens", r.stderr)
        self.assertFalse(self.out.exists())

    def test_cap_problems(self):
        df = pd.DataFrame([row("m", "gpqa", 1, 0, "Baseline", True, thinking=15040),     # at tolerance: fine
                           row("m", "gpqa", 2, 0, "Baseline", True, thinking=15041),
                           row("m", "gpqa", 3, 0, "Baseline", True, total=25000),       # at cap, not flagged
                           row("m", "gpqa", 4, 0, "Baseline", True, total=25000, finish="length"),
                           row("m", "lcb", 1, 0, "Baseline", True) | {"max_tokens_configured": 20000}])
        problems = bpt.cap_problems(df, {"thinking": 15000, "answer": 10000, "context": 32768}, 40)
        self.assertEqual(len(problems), 3, problems)
        self.assertTrue(any("m / gpqa: 1 rows think more" in p for p in problems))
        self.assertTrue(any("m / gpqa: 1 rows stop at the output cap without hit_token_cap" in p for p in problems))
        self.assertTrue(any("m / lcb: 1 rows have max_tokens_configured != 25000" in p for p in problems))

    def test_clashes(self):
        df = pd.DataFrame({"model": ["a", "a"], "benchmark": ["gpqa"] * 2, "prompt_id": ["Baseline"] * 2,
                           "model_id": ["a-gguf", "a-fp8"]})
        self.assertEqual(bpt.clashes(df), ["a / gpqa / Baseline: rows from a-gguf, a-fp8"])

    def test_aime_stats_deterministic(self):
        df = pd.DataFrame([{"model": "m", "benchmark": "aime24", "prompt_id": "Baseline", "question_id": q,
                            "is_correct": float(q == 1 or (q == 2 and s < 3))} for q in (1, 2, 3) for s in range(10)])
        (p1, lo, hi, p10), again = bpt.aime_stats(df)[("m", "aime24", "Baseline")], bpt.aime_stats(df)
        self.assertAlmostEqual(p1, 13 / 30)
        self.assertAlmostEqual(p10, 2 / 3)
        self.assertLessEqual(lo, p1)
        self.assertLessEqual(p1, hi)
        self.assertEqual(again[("m", "aime24", "Baseline")], (p1, lo, hi, p10))

    def test_pearson_table(self):
        tex = bpt.pearson_table({("qwen3_4b", "gpqa"): (0.93, 0.01), ("qwen3_4b", "lcb"): (-0.2, 0.6),
                                 ("qwen3_4b", "aime24"): None}, ["qwen3_4b"], ["aime24", "gpqa", "lcb", "social_iqa"], 7)
        self.assertIn(r"Qwen3-4B & n/a & $\mathbf{+0.93}$ & $-0.20$ & -- \\", tex)
        self.assertIn("across the 7 prompts", tex)


if __name__ == "__main__":
    unittest.main()
