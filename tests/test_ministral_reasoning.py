"""
Ministral 3 Reasoning setup: Mistral's reasoning prompt appended to the study prompt
(src/eval_base.py) and configs/model_ministral_reasoning.yaml against configs/model.yaml.

Run: python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import eval_base as eb  # noqa: E402


def load_cfg(stem: str) -> dict:
    return yaml.safe_load((ROOT / "configs" / f"{stem}.yaml").read_text())


class TestSystemPrompt(unittest.TestCase):
    def test_suffix_is_appended_after_a_blank_line(self):
        cfg = {"system_prompt": "Study prompt.", "system_suffix": "Model prompt."}
        self.assertEqual(eb.build_system_prompt(cfg), "Study prompt.\n\nModel prompt.")

    def test_prefix_still_prepends(self):
        cfg = {"system_prompt": "Study prompt.", "system_prefix": "Model prompt."}
        self.assertEqual(eb.build_system_prompt(cfg), "Model prompt.\n\nStudy prompt.")

    def test_no_study_prompt_sends_no_system_message(self):
        """The chat template then inserts the model's default system prompt itself."""
        cfg = {"system_prompt": "", "system_suffix": "Model prompt."}
        self.assertEqual(eb.build_system_prompt(cfg), "")

    def test_suffix_and_suffix_file_together_is_an_error(self):
        cfg = {"system_prompt": "Study prompt.", "system_suffix": "x",
               "system_suffix_file": "data/system_prompts/ministral_reasoning.txt"}
        with self.assertRaises(ValueError):
            eb.build_system_prompt(cfg)


class TestMinistralReasoningConfig(unittest.TestCase):
    def test_same_as_model_yaml_but_end_string_suffix_and_timeout(self):
        cfg, base = load_cfg("model_ministral_reasoning"), load_cfg("model")
        self.assertEqual(cfg.pop("forced_think_end"), "[/THINK]")
        self.assertEqual(cfg.pop("system_suffix_file"), "data/system_prompts/ministral_reasoning.txt")
        cfg.pop("request_timeout")
        base.pop("forced_think_end")
        self.assertEqual(cfg, base)

    def test_suffix_file_is_mistrals_thinking_prompt(self):
        cfg = {**load_cfg("model_ministral_reasoning"), "system_prompt": "Study prompt."}
        suffix = eb.load_system_suffix(cfg)
        self.assertIn("[THINK]", suffix)
        self.assertIn("[/THINK]", suffix)
        self.assertEqual(eb.build_system_prompt(cfg), "Study prompt.\n\n" + suffix)


if __name__ == "__main__":
    unittest.main()
