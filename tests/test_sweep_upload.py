"""
run_sweep.py --upload-list: run_vllm_sweep.sh uploads only the files the sweep wrote, never
the whole model folder (which pushed stale local copies of other prompt sets over newer,
judged files on HF in 2026-12).

Run: python -m unittest tests.test_sweep_upload -v
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import run_sweep as rs  # noqa: E402


def bare_unit(log_path: Path, n_problems: int = 2) -> rs.Unit:
    """A Unit with only what _write_round needs (no benchmark, no server)."""
    u = rs.Unit.__new__(rs.Unit)
    u.log_path, u.problems, u.config_block = log_path, [{}] * n_problems, {"model": "m"}
    u.results, u.round_span, u.last_write, u.written = {1: {}}, {1: [0.0, 1.0]}, {}, set()
    return u


class TestUploadList(unittest.TestCase):
    def test_only_files_this_run_wrote(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "logs"
            # an older system-prompt folder of the same model: must not be listed
            old = root / "bullshit_bench" / "m" / "Baseline"
            old.mkdir(parents=True)
            (old / "round-1_results.json").write_text("{}")
            (old / "summary.json").write_text("{}")

            ran = root / "bullshit_bench" / "m" / "controls" / "Neutral-Long"
            ran.mkdir(parents=True)
            u = bare_unit(ran)
            u.results[1] = {1: {"x": 1}, 2: {"x": 2}}
            u._write_round(1)
            (ran / "summary.json").write_text("{}")
            u.written.add(ran / "summary.json")   # what finish() records

            out = Path(d) / "logs" / "vllm_sweep" / "upload" / "list.txt"
            rs.write_upload_list(str(out), [u], str(root))
            self.assertEqual(out.read_text().splitlines(), [
                "bullshit_bench/m/controls/Neutral-Long/round-1_results.json",
                "bullshit_bench/m/controls/Neutral-Long/summary.json",
            ])
            self.assertEqual(json.loads((ran / "round-1_results.json").read_text())["round_elapsed_h"], 0.0003)

    def test_no_units_empties_an_old_list(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "list.txt"
            out.write_text("bullshit_bench/m/Baseline/round-1_results.json\n")
            rs.write_upload_list(str(out), [], d)   # what main() does before it runs anything
            self.assertEqual(out.read_text(), "")

    def test_no_path_writes_nothing(self):
        rs.write_upload_list(None, [], "logs")


if __name__ == "__main__":
    unittest.main()
