"""
scripts/paper_tex.py: LaTeX macro names and number formatting.

Run: python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import paper_tex as pt  # noqa: E402


class TestPaperTex(unittest.TestCase):
    def test_macro_name(self):
        self.assertEqual(pt.macro_name("Parity", "social_iqa", "CILo"), "ParitySocialIqaCILo")
        self.assertEqual(pt.macro_name("aa_omniscience"), "AaOmniscience")
        self.assertEqual(pt.macro_name("aime24"), "AimeTwoFour")
        self.assertEqual(pt.macro_name("global-mmlu lite"), "GlobalMmluLite")

    def test_num(self):
        self.assertEqual(pt.num(-0.94, signed=True), r"\ensuremath{-0.9}")
        self.assertEqual(pt.num(0.5, signed=True), r"\ensuremath{+0.5}")
        self.assertEqual(pt.num(75.94), r"\ensuremath{75.9}")
        self.assertEqual(pt.num(5950, digits=0), r"\ensuremath{5{,}950}")

    def test_newcommands(self):
        self.assertEqual(pt.newcommands({"Foo": "1", "BarBaz": r"\ensuremath{2}"}),
                         "\\newcommand{\\Foo}{1}\n\\newcommand{\\BarBaz}{\\ensuremath{2}}\n")


if __name__ == "__main__":
    unittest.main()
