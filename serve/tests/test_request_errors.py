"""What a client is told when its request cannot be served: every bad value and every failure is an HTTP error in the
API's own shape, never a dropped connection or a success with half a reply. Also a client that leaves mid-reply."""
import http.client
import json
import socket
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
MESSAGES = [{"role": "user", "content": "hi"}]
HUGE = 10 ** 400                                    # a JSON integer no float holds
CHAT, COMPLETIONS, MESSAGES_API, COUNT, RESPONSES = (
    "/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/messages/count_tokens", "/v1/responses")
KOBOLD, KOBOLD_STREAM = "/api/v1/generate", "/api/extra/generate/stream"
BODIES = {CHAT: {"messages": MESSAGES, "max_tokens": 8}, COMPLETIONS: {"prompt": "hi", "max_tokens": 8},
          MESSAGES_API: {"messages": MESSAGES, "max_tokens": 8}, COUNT: {"messages": MESSAGES},
          RESPONSES: {"input": "hi", "max_output_tokens": 8}, KOBOLD: {"prompt": "hi", "max_length": 8},
          KOBOLD_STREAM: {"prompt": "hi", "max_length": 8}}


class RoomEngine(MockEngine):
    """The engine ends the reply after one token: the KV pool has no room for the conversation to grow."""
    last = None

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
        yield 65
        self.last = {"finish": "room", "generated": 1, "prompt_tokens": len(ids)}


class EndlessEngine(MockEngine):
    """Writes until it is cancelled; `ended` is set when it stops."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.running, self.ended = threading.Event(), threading.Event()

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
        self.running.set()
        try:
            while not cancel.wait(0.01):
                yield 65
        finally:
            self.ended.set()


class Case(unittest.TestCase):
    ENGINE = MockEngine
    SCRIPT = "Thinking.</think>answer"

    def setUp(self):
        tok = ByteTokenizer()
        self.engine = self.ENGINE(tok, self.SCRIPT, max_context=4096)
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.address = self.httpd.server_address[:2]
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def post(self, path, body):
        """(status, text) of a POST; `body` is an object, or the bytes to send."""
        data = body if isinstance(body, bytes) else json.dumps({"model": self.svc.model, **body}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{self.address[1]}{path}", data=data,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode()


class BadValues(Case):
    def refused(self, path, body, *words):
        status, text = self.post(path, body)
        self.assertEqual(status, 400, (path, text[:200]))
        error = json.loads(text)["error"]
        self.assertEqual(error["type"], "invalid_request_error", path)
        for word in words:
            self.assertIn(word, error["message"], path)

    def test_an_integer_past_a_floats_range_names_its_field(self):
        for path in (CHAT, MESSAGES_API, RESPONSES, COMPLETIONS, KOBOLD, KOBOLD_STREAM):
            for field in ("temperature", "thinking_temperature", "presence_penalty"):
                for stream in (False, True):
                    with self.subTest(path=path, field=field, stream=stream):
                        self.refused(path, {**BODIES[path], field: HUGE, "stream": stream}, field)

    def test_a_kobold_temperature_range_with_a_bad_temperature(self):
        for temperature in (HUGE, [1], {"a": 1}, "warm"):
            with self.subTest(temperature=str(temperature)[:10]):
                self.refused(KOBOLD, {**BODIES[KOBOLD], "dynatemp_range": 0.5, "temperature": temperature},
                             "temperature")

    def test_a_kobold_max_length_that_is_no_number(self):
        for value in ([8], {"n": 8}, float("inf"), float("nan"), "many"):
            with self.subTest(value=value):
                self.refused(KOBOLD, {**BODIES[KOBOLD], "max_length": value}, "max_length", "integer")
        for value in (8, 8.0, "8"):                             # what a client may already send stays accepted
            with self.subTest(value=value):
                self.assertEqual(self.post(KOBOLD, {**BODIES[KOBOLD], "max_length": value})[0], 200)

    def test_a_deeply_nested_body(self):
        for path in BODIES:
            for depth in (5_000, 200_000):                      # 5000 is read as JSON and fails after it
                with self.subTest(path=path, depth=depth):
                    nested = "[" * depth + "]" * depth
                    body = json.dumps({"model": self.svc.model, **BODIES[path]})[:-1] + f', "metadata": {nested}}}'
                    status, text = self.post(path, body.encode())
                    self.assertIn(status, (200, 400), text[:200])
                    if depth > 100_000:
                        self.assertEqual(status, 400)
                        self.assertIn("nested too deeply", json.loads(text)["error"]["message"])

    def test_an_infinite_thinking_budget_is_answered(self):
        for path in (MESSAGES_API, COUNT):
            body = {**BODIES[path], "thinking": {"type": "enabled", "budget_tokens": float("inf")}}
            with self.subTest(path=path):
                self.assertIn(self.post(path, body)[0], (200, 400))


class AnthropicShape(Case):
    def error(self, path, body):
        status, text = self.post(path, body)
        reply = json.loads(text)
        self.assertEqual(reply["type"], "error", reply)
        self.assertEqual(set(reply["error"]), {"type", "message"}, reply)
        return status, reply["error"]["type"]

    def test_errors_before_the_stream(self):
        for path in (MESSAGES_API, COUNT):
            with self.subTest(path=path):
                self.assertEqual(self.error(path, {"messages": 1}), (400, "invalid_request_error"))
                self.assertEqual(self.error(path, b"{"), (400, "invalid_request_error"))


class NoRoom(Case):
    ENGINE = RoomEngine

    def test_a_reply_cut_for_room_is_an_error_on_every_api(self):
        for path in (CHAT, MESSAGES_API, RESPONSES, COMPLETIONS, KOBOLD):
            with self.subTest(path=path):
                status, text = self.post(path, BODIES[path])
                self.assertEqual(status, 500, text)
                self.assertIn("no room for this conversation", json.loads(text)["error"]["message"])

    def test_a_raw_stream_cut_for_room_ends_in_an_error(self):
        for path in (COMPLETIONS, KOBOLD_STREAM):
            with self.subTest(path=path):
                _, text = self.post(path, {**BODIES[path], "stream": True})
                self.assertIn("no room for this conversation", text)


class RefusedUnread(Case):
    """The server refuses before it reads the body; the client, still sending, gets the answer and no reset."""
    BIG = b" " * (8 << 20)

    def status(self, headers):
        c = http.client.HTTPConnection(*self.address, timeout=20)
        self.addCleanup(c.close)
        c.request("POST", CHAT, self.BIG, {"Content-Type": "application/json", **headers})
        return c.getresponse().status

    def test_a_wrong_key(self):
        self.httpd.router.shared.api_key = "right"
        self.assertEqual(self.status({"Authorization": "Bearer wrong"}), 401)

    def test_a_foreign_page(self):
        self.assertEqual(self.status({"Origin": "http://evil.example.com"}), 403)

    def test_a_body_over_the_limit(self):
        self.httpd.router.shared.max_payload = 1 << 20
        self.assertEqual(self.status({}), 413)


class HalfASurrogatePair(Case):
    """A tool argument the model wrote with half of an emoji's escape: the call still reaches the client."""
    SCRIPT = ('</think><tool_call>\n<function=note>\n<parameter=data>\n{"text": "a\\ud83d"}\n</parameter>\n</function>\n'
              "</tool_call>")
    SCHEMA = {"type": "object", "properties": {"data": {"type": "object"}}}
    TOOLS = {CHAT: [{"type": "function", "function": {"name": "note", "parameters": SCHEMA}}],
             MESSAGES_API: [{"name": "note", "input_schema": SCHEMA}],
             RESPONSES: [{"type": "function", "name": "note", "parameters": SCHEMA}]}

    def test_the_call_is_sent(self):
        for path, tools in self.TOOLS.items():
            for stream in (False, True):
                with self.subTest(path=path, stream=stream):
                    limit = "max_output_tokens" if path == RESPONSES else "max_tokens"
                    status, text = self.post(path, {**BODIES[path], "tools": tools, limit: 500, "stream": stream})
                    self.assertEqual(status, 200, text)
                    self.assertIn("a?", text)
                    self.assertNotIn("surrogates", text)


class ClientLeaves(Case):
    ENGINE = EndlessEngine

    def test_bytes_after_the_request_do_not_hide_the_hang_up(self):
        body = json.dumps({"model": self.svc.model, "messages": MESSAGES, "max_tokens": 1000}).encode()
        head = (f"POST {CHAT} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
                f"Content-Length: {len(body)}\r\n\r\n").encode()
        with socket.create_connection(self.address, timeout=10) as s:
            s.sendall(head + body)
            self.assertTrue(self.engine.running.wait(10))
            s.sendall(b"\r\n")
            time.sleep(0.2)
            self.assertFalse(self.engine.ended.is_set(), "bytes after the request are not a hang-up")
        self.assertTrue(self.engine.ended.wait(2), "the reply went on after its client left")


if __name__ == "__main__":
    unittest.main()
