"""Opt-in DeepSeek delimiter semantics. Default parser behavior must remain unchanged."""
from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

from serve import dsml, frontend, server

END = "</think>"
THOUGHT = 'I may answer with "hello! "'
ANSWER = "Hello, world!"

# Earlier default-changing fixes failed these literal-marker cases. The new
# mode deliberately does NOT promise to support them, but the default must.
LITERAL_CASES = (
    'The inch sign is ".\nThe literal token is "' + END + '" and more private draft.\n',
    'Using `"` in code. The marker is "' + END + '" before ready.\n',
    "Using '\"' as a literal. The marker is \"" + END + '" before ready.\n',
    r'prefix = "a\"b"; x=r"' + END + '" is literal.\n',
    'Use " as the delimiter; the end marker is "' + END + '" before the answer.\n',
    'Use /"/g for double quotes. The parser sees "' + END + 'suffix" as data, not a stop.\n',
    "Use /[\"']/g for double quotes. The parser sees \"" + END + 'suffix" as data, not a stop.\n',
    "const f = s=>/[\"']/g.test(s); The literal value is \"" + END + 'suffix" and more draft.\n',
    '<!-- " --> The literal marker is "' + END + 'suffix" and more draft.\n',
    '<!--\nThe literal value is "foo. "' + END + 'suffix" and more draft.\n-->\n',
)


def combined(events):
    return {kind: "".join(e.text for e in events if e.kind == kind) for kind in ("reasoning", "content")}


def splits(text):
    for i in range(len(text) + 1):
        yield (text[:i], text[i:])
    yield tuple(text)


def read_parser(chunks, reason, parse_tools, flag=None):
    kwargs = {} if flag is None else {"first_think_end": flag}
    p = dsml.DsmlOutputParser(thinking=True, tools=None, parse_tools=parse_tools, stream_tools=True, **kwargs)
    events = []
    for chunk in chunks:
        events.extend(p.feed(chunk))
    state_before_finish = p.state
    events.extend(p.finish(reason))
    return combined(events), state_before_finish


class FirstThinkEndParser(unittest.TestCase):
    def test_upstream_cases_in_explicit_mode(self):
        for thought, answer in ((THOUGHT, ANSWER),
                                ('I will pick "m doing well, thanks. "', '{"completion":"m doing well, thanks. "}'),
                                ('say "a " or "b "', "answer"),
                                ('Pick "a "', '"answer starts with a quote."')):
            text = thought + END + answer
            for pt in (True, False):
                for reason in ("stop", "length"):
                    for chunks in splits(text):
                        got, state = read_parser(chunks, reason, pt, True)
                        self.assertEqual((got, state), ({"reasoning": thought, "content": answer}, "content"))

    def test_default_and_false_preserve_earlier_literal_cases(self):
        for thought in LITERAL_CASES:
            text = thought + END + "Answer!"
            for pt in (True, False):
                for reason in ("stop", "length"):
                    for chunks in splits(text):
                        want = {"reasoning": thought, "content": "Answer!"}
                        default = read_parser(chunks, reason, pt)
                        self.assertEqual(default, (want, "content"))
                        self.assertEqual(read_parser(chunks, reason, pt, False), default)

    def test_default_explicit_false_retains_old_target_failure(self):
        text = THOUGHT + END + ANSWER
        for pt in (True, False):
            for reason in ("stop", "length"):
                for chunks in splits(text):
                    want = {"reasoning": text, "content": text if reason == "stop" else ""}
                    default = read_parser(chunks, reason, pt)
                    self.assertEqual(default, (want, "reasoning"))
                    self.assertEqual(read_parser(chunks, reason, pt, False), default)

    def test_optin_reasoning_only_does_not_invent_an_answer(self):
        for text, thought in ((THOUGHT, THOUGHT), (THOUGHT + END, THOUGHT), (THOUGHT + END + "\n", THOUGHT)):
            for pt in (True, False):
                for reason in ("stop", "length"):
                    for chunks in splits(text):
                        got, _ = read_parser(chunks, reason, pt, True)
                        self.assertEqual(got, {"reasoning": thought, "content": ""})

    def test_explicit_mode_cannot_distinguish_quoted_and_control_token(self):
        # Actual DS4 1214 tokenizer gives this non-special delimiter spelling the same ID in a quotation.
        # feed_token(is_special=False) must not pretend otherwise. Only explicit mode closes the literal token.
        for flag in (False, True):
            for pt in (True, False):
                p = dsml.DsmlOutputParser(thinking=True, parse_tools=pt, first_think_end=flag)
                ev = p.feed_token('The marker is "', is_special=False)
                ev += p.feed_token(END, is_special=False)
                ev += p.feed_token('" in reasoning.', is_special=False)
                if flag:
                    self.assertEqual(p.state, "content")
                    self.assertEqual(combined(ev + p.finish("stop")),
                                     {"reasoning": 'The marker is "', "content": '" in reasoning.'})
                else:
                    self.assertEqual(p.state, "reasoning")
                    ev += p.feed_token(END, is_special=False) + p.feed_token(ANSWER, is_special=False)
                    self.assertEqual(combined(ev + p.finish("stop")),
                                     {"reasoning": 'The marker is "' + END + '" in reasoning.', "content": ANSWER})

    def test_optin_still_parses_declared_dsml_calls_after_end(self):
        tools = [{"name": "lookup", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}]
        call = ('<｜DSML｜ calls>\n<｜DSML｜ invoke name="lookup">\n'
                '<｜DSML｜ parameter name="city" string="true">Berlin</｜DSML｜ parameter>\n'
                '</｜DSML｜ invoke>\n</｜DSML｜ calls>')
        for chunks in splits(THOUGHT + END + call):
            p = dsml.DsmlOutputParser(thinking=True, tools=tools, stream_tools=True, first_think_end=True)
            ev = []
            for chunk in chunks:
                ev.extend(p.feed(chunk))
            ev.extend(p.finish("stop"))
            self.assertEqual(combined(ev), {"reasoning": THOUGHT, "content": ""})
            calls = [e.call for e in ev if e.kind == "tool_call"]
            self.assertEqual([(c.name, c.arguments) for c in calls], [("lookup", {"city": "Berlin"})])


class NonSpecialThinkTokenizer(server.ByteTokenizer):
    # Matches DS4's property: delimiter token is ALWAYS recognized even with parse_special=False.
    SPECIALS = server.ByteTokenizer.SPECIALS + ["<think>", END]
    ALWAYS = ("<think>", END)


class FirstThinkEndHttp(unittest.TestCase):
    def setUp(self):
        self.tok = NonSpecialThinkTokenizer()
        self.engine = server.MockEngine(self.tok, THOUGHT + END + ANSWER)
        self.svc = server.Service(self.engine, self.tok, frontend.ChatTemplate(dsml.FIXTURE_TEMPLATE), model_name="deepseek41")
        self.svc.set_family("deepseek41")
        self.addCleanup(frontend.use_family, None)
        self.httpd = server.serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def use_script(self, text):
        self.engine.scripts = [self.tok.encode(x, parse_special=True) + self.tok.encode(server.IM_END, parse_special=True)
                               for x in ([text] if isinstance(text, str) else text)]
        self.engine.script = self.engine.scripts[0]
        self.engine.turns = 0

    def chat(self, stream=False, max_tokens=300, **extra):
        body = {"model": "deepseek41", "messages": [{"role": "user", "content": "Say hello."}],
                "max_tokens": max_tokens, "reasoning_effort": "high", "stream": stream,
                "stream_options": {"include_usage": True}, **extra}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as reply:
            if not stream:
                obj = json.load(reply)
                choice = obj["choices"][0]
                msg = choice["message"]
                return (msg.get("reasoning_content") or "", msg.get("content") or "", choice["finish_reason"], obj["usage"])
            chunks = [json.loads(line[5:]) for line in reply if line.startswith(b"data:") and line.strip() != b"data: [DONE]"]
        reasoning, content, finish, usage = "", "", None, None
        for ch in chunks:
            if ch.get("usage"):
                usage = ch["usage"]
            for c in ch.get("choices", []):
                delta = c.get("delta", {})
                reasoning += delta.get("reasoning_content") or ""
                content += delta.get("content") or ""
                finish = c.get("finish_reason") or finish
        return reasoning, content, finish, usage

    def test_config_optin_changes_chat_streaming_and_nonstreaming(self):
        self.assertEqual(self.tok.encode(END, parse_special=True), self.tok.encode(END, parse_special=False))
        self.assertEqual(len(self.tok.encode(END, parse_special=False)), 1)
        for stream in (False, True):
            self.assertFalse(self.svc.dsv41_first_think_end)
            off = self.chat(stream)
            # Non-streaming server deduplicates identical reasoning/content. Streaming cannot retract it.
            self.assertEqual(off[:3], (THOUGHT + END + ANSWER if stream else "", THOUGHT + END + ANSWER, "stop"))
            self.svc.dsv41_first_think_end = True
            on = self.chat(stream)
            self.svc.dsv41_first_think_end = False
            self.assertEqual(on[:3], (THOUGHT, ANSWER, "stop"))
            self.assertEqual(on[3]["completion_tokens"], off[3]["completion_tokens"])
            self.assertEqual(on[3]["completion_tokens_details"]["reasoning_tokens"], len(self.tok.encode(THOUGHT + END)))

    def test_tool_choice_none_uses_same_delimiter_mode(self):
        self.svc.dsv41_first_think_end = True
        tools = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]
        for stream in (False, True):
            self.assertEqual(self.chat(stream, tools=tools, tool_choice="none")[:3], (THOUGHT, ANSWER, "stop"))

    def test_raw_completions_unchanged(self):
        def raw():
            body = {"model": "deepseek41", "prompt": "Say hello.", "max_tokens": 300}
            req = urllib.request.Request(self.base + "/v1/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as reply:
                obj = json.load(reply)
                choice = obj["choices"][0]
                return choice["text"], choice["finish_reason"], obj["usage"]["completion_tokens"]
        self.svc.dsv41_first_think_end = False
        off = raw()
        self.svc.dsv41_first_think_end = True
        self.assertEqual(raw(), off)
        self.assertIn(END, off[0])

    def test_non_deepseek_family_does_not_activate_flag(self):
        # Even if template detection selected DSML, the explicit mode is restricted to this model family.
        self.svc.set_family(None)
        self.svc.dsv41_first_think_end = False
        off = self.chat()[:3]
        self.svc.dsv41_first_think_end = True
        self.assertEqual(self.chat()[:3], off)

    def test_reasoning_only_stop_and_length_are_not_fake_answers(self):
        self.svc.dsv41_first_think_end = True
        for stream in (False, True):
            for text in (THOUGHT, THOUGHT + END):
                self.use_script(text)
                self.assertEqual(self.chat(stream)[:3], (THOUGHT, "", "stop"))
                self.assertEqual(self.chat(stream, max_tokens=len(self.tok.encode(text)))[:3], (THOUGHT, "", "length"))

    def test_native_continuation_requires_real_assistant_boundary(self):
        for messages in (
            [{"role": "system", "content": "System"}, {"role": "assistant", "content": "Greeting"}],
            [{"role": "assistant", "content": "Greeting"}],
            [{"role": "system", "content": "System"},
             {"role": "assistant", "content": "Literal <｜Assistant｜><think> marker"}],
            [{"role": "user", "content": "Say hello."}, {"role": "assistant", "content": "First"},
             {"role": "assistant", "content": "Second"}],
        ):
            with self.subTest(messages=messages):
                with self.assertRaises(urllib.error.HTTPError) as caught:
                    self.chat(messages=messages, continue_final_message=True)
                self.assertEqual(caught.exception.code, 400)
                with caught.exception as response:
                    self.assertIn("DeepSeek template cannot open", response.read().decode())
        self.use_script(ANSWER)
        self.assertEqual(self.chat(messages=[{"role": "user", "content": "Say hello."},
                                             {"role": "assistant", "content": "Start"}],
                                   continue_final_message=True)[:3], ("", ANSWER, "stop"))
        self.use_script(ANSWER)
        self.assertEqual(self.chat(messages=[{"role": "user", "content": "Say hello."},
                                             {"role": "assistant", "content": ""},
                                             {"role": "assistant", "content": "Start"}],
                                   continue_final_message=True)[:3], ("", ANSWER, "stop"))
        self.use_script(ANSWER)
        self.assertEqual(self.chat(messages=[{"role": "user", "content": "Say hello."},
                                             {"role": "assistant", "content": "Literal <｜Assistant｜> marker"}],
                                   continue_final_message=True)[:3], ("", ANSWER, "stop"))
        self.use_script(ANSWER)
        self.assertEqual(self.chat(messages=[{"role": "user", "content": "Say hello."},
                                             {"role": "assistant", "content": "Start"}],
                                   continue_final_message=True, chat_template_kwargs={"enable_thinking": False})[:3],
                         ("", ANSWER, "stop"))

    def test_native_reasoning_continuation_preserves_eos_channels(self):
        partial = [{"role": "user", "content": "Say hello."},
                   {"role": "assistant", "reasoning_content": "Prior thought.", "content": ""}]
        for stream in (False, True):
            with self.subTest(stream=stream):
                self.assertFalse(self.svc.dsv41_first_think_end)
                self.use_script("More thought.")
                self.assertEqual(self.chat(stream, messages=partial, continue_final_message=True)[:3],
                                 ("More thought.", "", "stop"))
                self.use_script("More thought.")
                fallback = self.chat(stream)[:3]
                self.assertEqual(fallback, ("More thought." if stream else "", "More thought.", "stop"))
                self.use_script("More thought.")
                self.assertEqual(self.chat(stream, messages=partial, continue_final_message=True,
                                           max_tokens=len(self.tok.encode("More thought.")))[:3],
                                 ("More thought.", "", "length"))
                self.use_script("same" + END + "same")
                self.assertEqual(self.chat(stream, messages=partial, continue_final_message=True)[:3],
                                 ("same", "same", "stop"))
                self.use_script(LITERAL_CASES[0] + END + ANSWER)
                self.assertEqual(self.chat(stream, messages=partial, continue_final_message=True)[:3],
                                 (LITERAL_CASES[0], ANSWER, "stop"))

    def test_reasoning_close_retry_still_runs_when_explicitly_enabled(self):
        self.svc.dsv41_first_think_end = True
        self.svc.reasoning_close_retry = True
        for stream in (False, True):
            self.use_script([THOUGHT, ANSWER])
            result = self.chat(stream)
            self.assertEqual(self.engine.turns, 2)
            self.assertEqual(result[1:3], (ANSWER, "stop"))
            self.assertTrue(result[0].startswith(THOUGHT))
            self.assertNotIn(END, result[0])
            # A real delimiter with no content is not a request for the retry to invent an answer.
            self.use_script([THOUGHT + END, ANSWER])
            result = self.chat(stream)
            self.assertEqual(self.engine.turns, 1)
            self.assertEqual(result[:3], (THOUGHT, "", "stop"))


class FirstThinkEndConfig(unittest.TestCase):
    def setUp(self):
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("DS4_FIRST_THINK_END", None)

    def run_config(self, cfg, family, expected=None, error=None):
        class Reached(Exception): pass
        real_service = server.Service
        def selected(*args, **kwargs):
            svc = real_service(*args, **kwargs)
            if family is not None:
                svc.set_family(family)
            return svc
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "config.json"
            path.write_text(json.dumps(cfg), encoding="utf-8")
            def reached(svc, **kwargs):
                self.assertEqual(svc.family, family)
                self.assertIs(svc.dsv41_first_think_end, expected)
                raise Reached
            with mock.patch.object(server, "Service", selected), mock.patch.object(server, "serve", reached), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                if error:
                    with self.assertRaisesRegex(SystemExit, error):
                        server.main(["--engine", "mock", "--port", "0", "--config", str(path)])
                else:
                    with self.assertRaises(Reached):
                        server.main(["--engine", "mock", "--port", "0", "--config", str(path)])

    def test_run_config_default_false_true_and_invalid(self):
        for cfg, expected in (({}, False), ({"dsv41_first_think_end": False}, False),
                              ({"dsv41_first_think_end": True}, True)):
            self.run_config(cfg, "deepseek41", expected)
        for bad in (None, "true", 1, []):
            self.run_config({"dsv41_first_think_end": bad}, "deepseek41", error="dsv41_first_think_end")

    def test_env_flag_and_explicit_json_precedence(self):
        for env, cfg, expected in (("1", {}, True), ("0", {}, False), ("", {}, False),
                                   ("1", {"dsv41_first_think_end": False}, False),
                                   ("0", {"dsv41_first_think_end": True}, True),
                                   ("garbage", {"dsv41_first_think_end": True}, True),
                                   ("garbage", {"dsv41_first_think_end": False}, False)):
            with self.subTest(env=env, cfg=cfg):
                os.environ["DS4_FIRST_THINK_END"] = env
                self.run_config(cfg, "deepseek41", expected)
        for env in ("true", "2", "garbage"):
            os.environ["DS4_FIRST_THINK_END"] = env
            self.run_config({}, "deepseek41", error="DS4_FIRST_THINK_END must be 0 or 1")

    def test_foreign_family_ignores_even_malformed_flags(self):
        for family in (None, "qwen4", "hy4-flash"):
            for env in ("1", "garbage"):
                os.environ["DS4_FIRST_THINK_END"] = env
                for cfg in ({}, {"dsv41_first_think_end": True}, {"dsv41_first_think_end": "invalid"}):
                    self.run_config(cfg, family, False)

    def test_spawned_server_receives_inherited_shell_flag(self):
        # Exercise the actual process boundary and startup, with a mock engine.
        # The DS4 test selects DeepSeek at the same Service.set_family boundary as a native launch.
        script = """
import sys
from serve import server
class Reached(Exception): pass
real_service = server.Service
def selected(*args, **kwargs):
    svc = real_service(*args, **kwargs)
    if sys.argv[2] == 'ds4':
        svc.set_family('deepseek41')
    return svc
def reached(svc, **kwargs):
    print('FLAG=' + str(svc.dsv41_first_think_end), flush=True)
    raise Reached
server.Service = selected
server.serve = reached
try:
    server.main(['--engine', 'mock', '--port', '0', '--config', sys.argv[1]])
except Reached:
    pass
"""
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "config.json"
            path.write_text("{}", encoding="utf-8")
            for family, value, expected in (("ds4", "1", "True"), ("ds4", "0", "False"), ("foreign", "garbage", "False")):
                env = dict(os.environ, DS4_FIRST_THINK_END=value, STRATA_BLOCKING_CONSOLE="1")
                proc = subprocess.run([sys.executable, "-c", script, str(path), family], cwd=str(Path(__file__).resolve().parents[1]),
                                      env=env, capture_output=True, text=True, timeout=30)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertIn("FLAG=" + expected, proc.stdout)


if __name__ == "__main__":
    unittest.main()
