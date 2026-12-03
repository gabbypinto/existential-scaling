"""
src/eval_base.py: one config samples the same way on llama.cpp and vLLM
(`sampler_semantics`), and llama.cpp requests behave as in the phase-1 runs.
HTTP calls are mocked; no servers needed.

Run: python -m unittest discover -s tests -v
"""
import json as jsonlib  # the mocks take a `json=` keyword, like requests.post
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import eval_base as eb  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MAIN = eb.load_config(str(ROOT / "configs" / "model.yaml"))
CARD = eb.load_config(str(ROOT / "configs" / "model_card.yaml"))
BULLSHIT = eb.load_config(str(ROOT / "configs" / "model_bullshit.yaml"))


class FakeResponse:
    def __init__(self, payload=None, lines=None):
        self._payload = payload or {}
        self._lines = lines or []

    def json(self):
        return self._payload

    def raise_for_status(self):
        pass

    def iter_lines(self):
        return iter(self._lines)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def sse(obj):
    return b"data: " + jsonlib.dumps(obj).encode()


class TestSamplingParams(unittest.TestCase):
    def test_main_config_is_phase1(self):
        self.assertEqual(eb.sampler_semantics(MAIN), "llamacpp")
        self.assertEqual(eb.forced_think_end(MAIN), "\n</think>\n\n")
        l = eb.sampling_params(MAIN, 0.6, "llamacpp")
        self.assertEqual(l, {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.05,
                             "presence_penalty": 1.5})                  # llama.cpp default chain

    def test_vllm_with_llamacpp_semantics_uses_the_plugin(self):
        with mock.patch.dict(os.environ, {"VLLM_LLAMACPP_SAMPLING": ""}):
            with self.assertRaises(RuntimeError):                       # never silently native
                eb.sampling_params(MAIN, 0.6, "vllm")
        with mock.patch.dict(os.environ, {"VLLM_LLAMACPP_SAMPLING": "1"}):
            v = eb.sampling_params(MAIN, 0.6, "vllm")
        self.assertEqual({k: v[k] for k in ("top_p", "top_k", "min_p", "presence_penalty")},
                         {"top_p": 1.0, "top_k": 0, "min_p": 0.0, "presence_penalty": 0.0})
        self.assertEqual(v["vllm_xargs"], {"llamacpp_sampling": 1, "lc_top_k": 20, "lc_top_p": 0.95,
                                           "lc_min_p": 0.05, "lc_presence": 1.5, "lc_frequency": 0.0,
                                           "lc_last_n": 64})

    def test_vllm_semantics(self):
        v = eb.sampling_params(CARD, 0.6, "vllm")
        self.assertEqual(v, {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0})
        l = eb.sampling_params(CARD, 0.6, "llamacpp")
        self.assertEqual(l["samplers"], ["penalties", "temperature", "min_p", "top_k", "top_p"])
        self.assertEqual(eb.sampling_params(BULLSHIT, 0.0, "vllm")["min_p"], 0.05)  # as the 2026-11 sweep


class TestForceAnswer(unittest.TestCase):
    def test_phase1_behaviour(self):
        calls = []

        def post(url, json=None, **kw):
            calls.append((url.rsplit("/", 1)[-1], json))
            if url.endswith("/apply-template"):
                return FakeResponse({"prompt": "<|im_start|>assistant\n<think>\n"})
            if url.endswith("/tokenize"):
                return FakeResponse({"tokens": [1, 2, 3]})
            final = {"content": "", "stop": True, "stop_type": "eos", "tokens_predicted": 7, "timings": {}}
            return FakeResponse(lines=[sse({"content": "ANSWER"}), sse(final)])

        with mock.patch.object(eb.requests, "post", side_effect=post):
            text, final = eb._force_answer({**MAIN, "port": 1}, [{"role": "user", "content": "q"}],
                                           {"temperature": 0.6}, "thinking text", "abc", 10000, 60, quiet=True)
        completion = next(j for name, j in calls if name == "completion")
        self.assertTrue(completion["prompt"].endswith("<think>\nthinking text\n</think>\n\nabc"))
        self.assertEqual(completion["n_predict"], 10000 - 3)            # max_output - answer so far
        self.assertEqual(text, "ANSWER")


class TestQueryPayload(unittest.TestCase):
    def payload(self, cfg, engine):
        cfg = {**cfg, "port": 1, "model": "m", "engine": engine}
        sent = []

        def post(url, json=None, **kw):
            sent.append(json)
            chunk = {"choices": [{"delta": {"content": "\\boxed{1}"}, "finish_reason": "stop"}],
                     "usage": {"prompt_tokens": 5, "completion_tokens": 3}}
            return FakeResponse(lines=[sse(chunk)])

        with mock.patch.object(eb.requests, "post", side_effect=post), \
                mock.patch.dict(os.environ, {"VLLM_LLAMACPP_SAMPLING": "1"}):
            eb.query("q", cfg, 0.6, quiet=True)
        return sent[0]

    def test_budget_and_template_kwargs(self):
        l = self.payload(MAIN, "llamacpp")
        v = self.payload(MAIN, "vllm")
        self.assertEqual(l["max_tokens"], 15000)                        # phase 1; phase 2 answers
        self.assertEqual((v["max_tokens"], v["thinking_token_budget"]), (25000, 15000))
        self.assertEqual(l["chat_template_kwargs"], v["chat_template_kwargs"])
        self.assertIn("vllm_xargs", v)
        self.assertNotIn("samplers", l)
        self.assertNotIn("repetition_penalty", l)


if __name__ == "__main__":
    unittest.main()
