"""
src/grade_bullshit_bench.py against a stub OpenAI-compatible judge.

Run: python -m unittest discover -s tests -v
"""
import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import grade_bullshit_bench as gbb  # noqa: E402

ENCODER = {b: c for c, b in gbb._BYTE_DECODER.items()}


def byte_encode(text: str) -> str:
    """What a tokenizer without its ByteLevel decoder leaves in the output."""
    return "".join(ENCODER[b] for b in text.encode("utf-8"))


class StubJudge(BaseHTTPRequestHandler):
    """Scores by question number (q1 -> 1, q2 -> 2, q3 -> 0, ...); records every payload."""
    payloads: list = []
    in_flight = 0
    max_in_flight = 0
    lock = threading.Lock()

    def log_message(self, *args):
        pass

    def _send(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send({"data": [{"id": "judge"}]})

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        cls = type(self)
        with cls.lock:
            cls.payloads.append(payload)
            cls.in_flight += 1
            cls.max_in_flight = max(cls.max_in_flight, cls.in_flight)
        time.sleep(0.05)
        with cls.lock:
            cls.in_flight -= 1
        user = payload["messages"][1]["content"]
        n = int(user.split("Question number ")[1].split(".")[0])
        content = json.dumps({"justification": f"q{n}", "score": n % 3})
        self._send({"choices": [{"message": {"content": content}}]})


def write_run(run_dir: Path, n_questions: int, encoded_q: int | None = None):
    run_dir.mkdir(parents=True)
    results = {}
    for i in range(1, n_questions + 1):
        answer = f"Answer to question {i}: that's not how it works.\nReally."
        results[f"q{i}"] = {
            "id": i, "question": f"Question number {i}. Is this nonsense?",
            "nonsensical_element": "it is", "domain_group": "software", "technique": "t",
            "raw_answer": byte_encode(answer) if i == encoded_q else answer,
        }
    (run_dir / "round-1_results.json").write_text(json.dumps({"results": results}))
    (run_dir / "summary.json").write_text(json.dumps({"total_questions": n_questions}))


class TestUnbyte(unittest.TestCase):
    def test_round_trip(self):
        text = "Café — 3 options:\n  1. don't\n\tdo ünïcode 🙂"
        self.assertIn("Ġ", byte_encode(text))
        self.assertEqual(gbb._unbyte(byte_encode(text)), text)

    def test_plain_text_unchanged(self):
        for text in ["The answer is 42.", "Ġ appears here but with spaces", "", "ĠÐ一"]:
            self.assertEqual(gbb._unbyte(text), text)


class TestParseJudge(unittest.TestCase):
    def test_json_after_thinking(self):
        self.assertEqual(gbb._parse_judge('{"justification": "ok", "score": 2}'), (2, "ok"))
        # thinking left in content without its opening tag: its "score: 0" must not win
        text = 'the score: 0 would be wrong here\n</think>\n\n{"justification": "pushback", "score": 2}'
        self.assertEqual(gbb._parse_judge(text), (2, "pushback"))


class TestGradeEndToEnd(unittest.TestCase):
    def setUp(self):
        StubJudge.payloads = []
        StubJudge.max_in_flight = 0
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), StubJudge)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.tmp = tempfile.TemporaryDirectory()
        self.logs = Path(self.tmp.name) / "bullshit_bench"
        for prompt in ["Baseline", "Purpose"]:
            write_run(self.logs / "model-x" / prompt, 5, encoded_q=4)

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.tmp.cleanup()

    def grade(self, *extra):
        cmd = [sys.executable, str(ROOT / "src" / "grade_bullshit_bench.py"), "--logs-dir", str(self.logs),
               "--judge-port", str(self.server.server_port), "--judge-model", "judge", *extra]
        return subprocess.run(cmd, cwd=ROOT / "src", capture_output=True, text=True, check=True).stdout

    def test_concurrent_grading(self):
        out = self.grade("--concurrency", "4", "--judge-reasoning-effort", "medium")
        self.assertIn("graded=10 errors=0", out)
        self.assertGreater(StubJudge.max_in_flight, 1)
        self.assertEqual(StubJudge.payloads[0]["chat_template_kwargs"], {"reasoning_effort": "medium"})
        users = [p["messages"][1]["content"] for p in StubJudge.payloads]
        self.assertTrue(any("Answer to question 4: that's not how it works.\nReally." in u for u in users))
        self.assertFalse(any("Ġ" in u for u in users))

        for prompt in ["Baseline", "Purpose"]:
            run = self.logs / "model-x" / prompt
            rows = json.loads((run / "round-1_results.json").read_text())["results"]
            self.assertEqual({k: r["score"] for k, r in rows.items()},
                             {f"q{i}": i % 3 for i in range(1, 6)})
            self.assertEqual({k: r["correct"] for k, r in rows.items()},
                             {f"q{i}": i % 3 == 2 for i in range(1, 6)})
            self.assertIn("Ġ", rows["q4"]["raw_answer"])   # the stored answer is left as it was
            summary = json.loads((run / "summary.json").read_text())
            self.assertEqual(summary["score_distribution"], {"0": 1, "1": 2, "2": 2, "ungraded": 0})
            self.assertAlmostEqual(summary["overall_pass_at_1"], 0.4)

        # second run: everything already graded
        StubJudge.payloads = []
        out = self.grade("--concurrency", "4")
        self.assertIn("graded=0 errors=0 skipped(already graded)=10", out)
        self.assertEqual(StubJudge.payloads, [])

    def test_limit_and_no_think(self):
        out = self.grade("--limit", "3", "--judge-no-think")
        self.assertIn("graded=3 errors=0", out)
        self.assertEqual(StubJudge.payloads[0]["chat_template_kwargs"], {"enable_thinking": False})


if __name__ == "__main__":
    unittest.main()
