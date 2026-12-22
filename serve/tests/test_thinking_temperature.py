"""The `thinking_temperature` request field: the thinking block's temperature, then `temperature` for the answer. The
service splits the reply at the closing tag, so each engine run gets the one temperature it samples at."""
from __future__ import annotations

import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.config import checked_sampling  # noqa: E402
from serve.engine.mock import MockEngine  # noqa: E402
from serve.engine.process import ProcessEngine  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


class RecordingEngine(MockEngine):
    """Keeps the sampling keys of every run's GEN line; the first run thinks, the next one answers. Like the engine, a
    set `stop_soon` ends the run."""

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None, stop_soon=None):
        self.lines.append(ProcessEngine.sampling_keys(sampling))
        text = self.tok.encode("Thinking.</think>" if len(self.lines) == 1 else "answer")
        for t in text + self.tok.encode("<|im_end|>", parse_special=True):
            if stop_soon is not None and stop_soon.is_set():
                return
            yield t


class ThinkingTemperature(unittest.TestCase):
    def lines(self, **sampling):
        tok = ByteTokenizer()
        engine = RecordingEngine(tok, "", max_context=4096)
        engine.lines = []
        svc = Service(engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        ids = tok.encode("hi")
        done = [v for k, v in svc.run(ids, True, None, 200, sampling, threading.Event()) if k == "done"]
        self.assertEqual(done[-1]["finish"], "stop")
        return engine.lines

    def test_the_thinking_and_the_answer_run_at_their_own_temperature(self):
        self.assertEqual(self.lines(temperature=0.6, thinking_temperature=0.9),
                         [" temperature=0.9", " temperature=0.6 reply=2"])

    def test_zero_is_a_thinking_temperature(self):
        self.assertEqual(self.lines(temperature=0.6, thinking_temperature=0),
                         ["", " temperature=0.6 reply=2"])          # greedy, then not

    def test_a_request_cannot_write_into_the_engines_command(self):
        lines = self.lines(temperature=0.6, thinking_temperature=0.9, think_close=1, think_close_seq="1\nQUIT")
        self.assertEqual(lines, [" temperature=0.9", " temperature=0.6 reply=2"])

    def test_out_of_range_is_refused(self):
        with self.assertRaises(ValueError):
            checked_sampling({"thinking_temperature": -1})
        checked_sampling({"thinking_temperature": 0})
        checked_sampling({"thinking_temperature": 0.9})


if __name__ == "__main__":
    unittest.main()
