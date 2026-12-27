import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from guarded_text import ask


def event(delta=None, stop=None):
    item = {"index": 0, "finish_reason": stop, "delta": delta or {}}
    return b"data: " + json.dumps({"choices": [item]}).encode() + b"\n"


def completed(text, stop="stop"):
    n = 32768 if stop == "length" else 5
    usage = {"prompt_tokens": 23, "completion_tokens": n, "total_tokens": 23 + n,
             "prompt_tokens_details": {"cached_tokens": 0},
             "n2_recovery": {"trigger": "none", "thinking_tokens": 1, "period": 0, "forced_tokens": 0}}
    return [event({"content": text}), event(stop=stop),
            b"data: " + json.dumps({"choices": [], "usage": usage}).encode() + b"\n",
            b"data: [DONE]\n"]


class Stream:
    status = 200

    def __init__(self, chunks):
        self.chunks, self.closed = chunks, False

    def __iter__(self):
        yield from self.chunks
        raise AssertionError("continued reading after termination")

    def getheader(self, name, default=""):
        return "text/event-stream"

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.closed = True


class LiveTest(unittest.TestCase):
    def exercise(self, *sequences):
        streams, sent = [], []

        class Client:
            def __init__(self, host, port, **kwargs):
                if host != "127.0.0.1" or port != 8888 or any(not s.closed for s in streams):
                    raise AssertionError("unsafe retry")

            def request(self, method, url, data, headers):
                sent.append(json.loads(data))

            def getresponse(self):
                streams.append(Stream(sequences[len(streams)]))
                return streams[-1]

            def close(self):
                pass

        with patch("recovery_trials.http.client.HTTPConnection", Client):
            reply = ask("Synthetic arithmetic prompt.", mode="cycle")
        self.assertTrue(all(s.closed for s in streams))
        return reply, sent

    def test_return_only_one_full_replacement(self):
        reply, sent = self.exercise([event({"content": "é" * 2047}), event({"content": "é"})],
                                    completed("replacement"))
        self.assertEqual(reply.alarms, (4096,))
        self.assertEqual(reply.text, "replacement")
        self.assertNotIn("replacement", repr(reply))
        self.assertEqual(len(sent), 2)
        self.assertNotIn("tools", sent[0])
        self.assertEqual(sent[1], dict(sent[0], temperature=.6, repetition_penalty=1.05))
        self.assertNotIn("é", json.dumps(sent, ensure_ascii=False))

    def test_no_retry_after_success_or_protocol_error(self):
        reply, sent = self.exercise(completed("fine"))
        self.assertEqual(len(sent), 1)
        self.assertEqual(reply.text, "fine")
        self.assertEqual(reply.alarms, ())
        for delta in [{"reasoning": "x" * 4096}, {"tool_calls": [{}]}, {"reasoning_content": "abc"}]:
            with self.assertRaises(ValueError):
                self.exercise([event(delta)])

    def test_never_return_partial_repetition_or_make_a_third_attempt(self):
        loop = [event({"content": "AB" * 2500})]
        reply, sent = self.exercise(loop, loop)
        self.assertEqual(reply.alarms, (4096, 4096))
        self.assertEqual(len(sent), 2)
        self.assertIsNone(reply.text)

    def test_incomplete_or_blank_reply_is_not_given_to_the_caller(self):
        for text, reason in [("fragment", "length"), ("  ", "stop")]:
            reply, sent = self.exercise(completed(text, reason))
            self.assertEqual(len(sent), 1)
            self.assertIsNone(reply.text)
            self.assertEqual(reply.limited, reason == "length")

    def test_disconnect_is_never_retried(self):
        with patch("guarded_text.request", side_effect=ConnectionResetError) as send:
            with self.assertRaises(ConnectionResetError):
                ask("Synthetic arithmetic prompt.", mode="budget")
            send.assert_called_once()

    def test_reject_unsafe_settings_before_connecting(self):
        with patch("recovery_trials.http.client.HTTPConnection") as connect:
            for args in ({"mode": "server"}, {"mode": "off"}, {"port": 0}, {"port": 65536}):
                with self.assertRaises(ValueError):
                    ask("hi", **args)
            for prompt in ("", " ", None, {"tools": []}):
                with self.assertRaises(ValueError):
                    ask(prompt, mode="budget")
            connect.assert_not_called()
