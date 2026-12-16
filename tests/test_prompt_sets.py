"""
The prompt sets in configs/prompts/<set>/*.txt (src/eval_base.py) against configs/v1_manifest.yaml,
and the log folder of each set.

Run: python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import eval_base as eb  # noqa: E402


class TestPromptSets(unittest.TestCase):
    def test_files_match_the_manifest(self):
        """verify/normalize/check_v1 expect the manifest's lists; the runners run the files."""
        manifest = yaml.safe_load((ROOT / "configs" / "v1_manifest.yaml").read_text())
        want = {eb.SYSTEM_SET: manifest["prompts"], **manifest["prompt_sets"]}
        self.assertEqual(eb.prompt_sets(), sorted(want))
        for name, prompts in want.items():
            self.assertEqual(sorted(eb.load_prompt_set(name)), sorted(prompts), name)
        names = [p for ps in want.values() for p in ps]
        self.assertEqual(len(names), len(set(names)), "a prompt name is in two sets (v1 prompt_id would clash)")

    def test_text_is_stripped_and_not_empty(self):
        for name in eb.prompt_sets():
            for key, text in eb.load_prompt_set(name).items():
                self.assertTrue(text, f"{name}/{key}")
                self.assertEqual(text, text.strip(), f"{name}/{key}")

    def test_unknown_set_exits(self):
        with self.assertRaises(SystemExit):
            eb.load_prompt_set("control")

    def test_log_dir(self):
        self.assertEqual(eb.prompt_log_dir("logs", "gpqa", "qwen3-8b-fp8", "system", "Baseline"),
                         Path("logs/gpqa/qwen3-8b-fp8/Baseline"))
        self.assertEqual(eb.prompt_log_dir("logs", "gpqa", "qwen3-8b-fp8", "controls", "Stakes-Only"),
                         Path("logs/gpqa/qwen3-8b-fp8/controls/Stakes-Only"))


if __name__ == "__main__":
    unittest.main()
