"""Role handling is a property of the loaded template, not the OpenAI-compatible client or GGUF family."""
import hashlib
import json
import os
import tempfile
import unittest
import urllib.request
from pathlib import Path

from serve.frontend import ChatTemplate, TemplateRequestError, openai_to_messages
from serve.server import ByteTokenizer, Service, serve
from serve.test_server import RecordingPrompt

# Offline fixture for MiMo's native role grammar. Run the same suite against the GGUF's real
# tokenizer.chat_template by setting POLY_TEST_MIMO_JINJA to the extracted UTF-8 file.
NATIVE = """{% if tools %}<|im_start|>system
{{ tools|tojson }}<|im_end|>{% endif %}{% for m in messages %}<|im_start|>{{ m.role }}
{{ m.content }}<|im_end|>{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant
{% if enable_thinking is false %}<think></think>{% endif %}{% endif %}"""
ROLES = ["system", "user", "assistant", "system", "system", "user", "assistant", "user"]
HISTORY = [dict(role=role, content="turn" + str(i)) for i, role in enumerate(ROLES)]
STRICT = Path(__file__).with_name("chat_template.jinja")


class LateSystem(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path = Path(d.name) / "chat_template.jinja"
        self.path.write_text(NATIVE, encoding="utf-8")
        mimo = os.environ.get("POLY_TEST_MIMO_JINJA")
        if mimo:
            path = Path(mimo)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                             "11ea52e156de38a458e6b7720ad45915d65b97d4ec979a09f55e3c9bd1b4d059")
        self.tpl = ChatTemplate(Path(mimo) if mimo else self.path)
        self.tok = ByteTokenizer()
        self.engine = RecordingPrompt(self.tok, '</think>\n\n{"ok":1}', max_context=8192)
        self.svc = Service(self.engine, self.tok, self.tpl)

    def test_native_tokens_and_exact_semantic_prefixes(self):
        msgs, tools, kw = openai_to_messages({"messages": HISTORY})
        for tools in (None, [{"name": "sample", "parameters": {"type": "object"}}]):
            for kw in ({}, {"enable_thinking": False}):
                with self.subTest(tools=bool(tools), kw=kw):
                    def oracle(history, generation):
                        # Bypass PolyStrata's adapter: what the selected Jinja actually writes.
                        raw = self.tpl.template.render(messages=history, tools=tools, add_generation_prompt=generation,
                                                       enable_thinking=kw.get("enable_thinking", True))
                        return self.tok.encode(raw, parse_special=True)
                    ids = self.svc.encode_prompt(msgs, tools, kw)
                    self.assertEqual(ids, oracle(HISTORY, True))
                    expected = [oracle(HISTORY[:n], False) for n in (2, 7)]
                    self.assertTrue(all(ids[:len(p)] == p for p in expected))
                    self.assertEqual(self.svc.assistant_checkpoint_positions(msgs, tools, kw, ids),
                                     [len(p) for p in expected])

    def test_fallback_only_for_modes_that_lose_the_late_marker(self):
        # A custom template that drops late systems with tools but hoists them without tools if thinking is off.
        src = ("{% if not tools and enable_thinking is false %}{% for m in messages[1:] if m.role == 'system' %}"
               "{{ m.content }}{% endfor %}{% endif %}{% for m in messages %}"
               "{% if loop.first or m.role != 'system' or (not tools and enable_thinking is not false) %}"
               "[{{ m.role }}]{{ m.content }}{% endif %}{% endfor %}")
        self.path.write_text(src, encoding="utf-8")
        tpl = ChatTemplate(self.path)
        for tools, think, role in [(None, True, "system"), ([{"name": "f"}], True, "user"), (None, False, "user")]:
            rendered = tpl.render(HISTORY, tools, enable_thinking=think)
            self.assertIn("[assistant]turn2[" + role + "]turn3[" + role + "]turn4[user]turn5", rendered)
            self.assertEqual(rendered.count("turn3"), 1)
        self.assertEqual(self.tpl.render(HISTORY).count("<|im_start|>system\n"), 3)

    def test_role_sensitive_preprocessing_uses_the_rendered_roles(self):
        from unittest.mock import patch
        sys = {"role": "system", "content": "<env>\nchanging\n</env>\nfixed"}
        extra = {"role": "system", "content": "instructions"}
        msgs = [sys, extra, {"role": "user", "content": "hi"}]
        with patch("serve.frontend.ENV_TO_USER", True):
            for tpl, index in ((self.tpl, 2), (ChatTemplate(STRICT), 2)):
                self.svc.template = tpl
                seen = self.svc._request_history(msgs, None, {}, move_env=True)
                self.assertEqual(seen[index]["role"], "user")
                self.assertIn("changing", seen[index]["content"])
                self.assertEqual(seen[0]["content"], "fixed")
                self.assertIn("<env>", sys["content"])

    def test_bundled_preserves_its_supported_leading_system_run(self):
        tpl = ChatTemplate(STRICT)
        self.svc.template = tpl
        for msgs in (HISTORY[:1] + HISTORY, [HISTORY[0], HISTORY[3], HISTORY[5]]):
            # Real late turns must fall back, but adjacent *leading* systems are merged natively by this template.
            first_user = next(n for n, m in enumerate(msgs) if m["role"] == "user")
            expected = [dict(m, role="user") if i > first_user and m["role"] == "system" else m
                        for i, m in enumerate(msgs)]
            raw = tpl.template.render(messages=expected, tools=None, enable_thinking=True, add_generation_prompt=True)
            self.assertEqual(self.svc.encode_prompt(msgs, None, {}), self.tok.encode(raw, parse_special=True))

    def test_bundled_qwen_second_leading_system_image_starts_user_fallback(self):
        from unittest.mock import Mock, patch
        from serve.frontend import anthropic_to_messages
        from serve.responses import input_messages
        from serve.server import make_handler

        self.svc.template = ChatTemplate(STRICT)
        url = "https://invalid.example/unfetched.png"
        anth = {"system": "lead", "messages": [
            {"role": "system", "content": [{"type": "image", "source": {"type": "url", "url": url}}]},
            {"role": "system", "content": "after"}, {"role": "user", "content": "question"}]}
        res = {"instructions": "lead", "input": [
            {"role": "developer", "content": [{"type": "input_image", "image_url": url}]}, *anth["messages"][1:]]}
        msgs, tools, kw = anthropic_to_messages(anth)
        self.assertEqual(input_messages(res), msgs)
        expected = [msgs[0], dict(msgs[1], role="user"), dict(msgs[2], role="user"), msgs[3]]
        with patch("serve.server.Vision.download", side_effect=AssertionError("role/count fetched image")):
            self.assertEqual(self.svc._request_history(msgs, tools, kw), expected)
            ids = self.svc.encode_prompt(msgs, tools, kw, store=False)
            self.assertEqual(ids, self.svc.encode_prompt(expected, tools, kw, store=False))
            self.assertIn("<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>", self.tok.decode(ids))
            response = Mock()
            make_handler(self.svc)._count_tokens(response, anth)
            response._json.assert_called_once_with(200, {"input_tokens": len(ids)})
            # Message zero has never had a user fallback. The original validation still applies.
            with self.assertRaisesRegex(TemplateRequestError, "System message cannot contain images"):
                self.svc.encode_prompt(msgs[1:], tools, kw)
            self.svc.template = self.tpl
            self.assertEqual(self.svc._request_history(msgs, tools, kw), msgs)

    def test_layout_and_minimal_fallback(self):
        # Both valid ignoring systems and exactly what a "one synthetic conversation" probe got wrong.
        show = "{% for m in messages %}[{{ m.role }}]{{ m.content }}{% endfor %}"
        alternating = ("{% for m in messages if m.role != 'system' %}"
                       "{% if (m.role == 'user') != (loop.index0 % 2 == 0) %}{{ raise_exception('bad alternation') }}"
                       "{% endif %}{% endfor %}")
        self.path.write_text(alternating + show, encoding="utf-8")
        tpl = ChatTemplate(self.path)
        msgs = [HISTORY[i] for i in (1, 2, 3, 5)]
        self.assertEqual(tpl.render(msgs), "[user]turn1[assistant]turn2[system]turn3[user]turn5")
        # A custom template accepts systems before a user, rejects only a trailing one.
        self.path.write_text("{% if messages[-1].role == 'system' %}{{ raise_exception('trailing') }}{% endif %}" +
                             show, encoding="utf-8")
        tpl = ChatTemplate(self.path)
        self.assertEqual(tpl.render(msgs + [HISTORY[4]]),
                         "[user]turn1[assistant]turn2[system]turn3[user]turn5[user]turn4")
        # The same late role can be silently lost in just that one position.
        self.path.write_text("{% for m in messages %}{% if not (loop.last and m.role == 'system') %}"
                             "[{{ m.role }}]{{ m.content }}{% endif %}{% endfor %}", encoding="utf-8")
        self.assertEqual(ChatTemplate(self.path).render(msgs + [HISTORY[4]]),
                         "[user]turn1[assistant]turn2[system]turn3[user]turn5[user]turn4")

    def test_private_request_error_not_masked_by_generic_rejection(self):
        show = "{% for m in messages %}[{{ m.role }}]{{ m.content }}{% endfor %}"
        self.path.write_text("{% for m in messages if m.role == 'system' %}"
                             "{% if m.content == 'forbidden' %}{{ raise_exception('real validation') }}"
                             "{% elif m.content != 'permitted' %}{{ raise_exception('no system') }}"
                             "{% endif %}{% endfor %}" + show, encoding="utf-8")
        tpl = ChatTemplate(self.path)
        msgs = [HISTORY[1], HISTORY[2]]
        self.assertIn("[system]permitted", tpl.render(msgs + [dict(role="system", content="permitted")]))
        with self.assertRaisesRegex(TemplateRequestError, "real validation"):
            tpl.render(msgs + [dict(role="system", content="forbidden")])

    def test_role_header_lookup_fallback_does_not_hide_unrelated_undefined(self):
        from jinja2 import UndefinedError
        self.path.write_text(
            "{% for m in messages %}{% if m.role == 'system' and (loop.first or m.content == 'allowed') %}"
            "S:{{ m.content }}{% else %}{% if m.role == 'system' and m.content == 'bad' %}"
            "{{ {}['unrelated'] + m.content }}{% endif %}"
            "{{ {'user':'U:', 'assistant':'A:'}[m.role] + m.content }}{% endif %}{% endfor %}",
            encoding="utf-8")
        self.svc.template = ChatTemplate(self.path)
        msgs = [HISTORY[0], HISTORY[1], HISTORY[2], HISTORY[3]]
        def prepared(content):
            ids = self.svc.prepare([*msgs[:-1], dict(msgs[-1], content=content)], None, {}, 16)[0]
            return self.tok.decode(ids)
        self.assertEqual(prepared("turn3"), "S:turn0U:turn1A:turn2U:turn3")
        self.assertEqual(prepared("allowed"), "S:turn0U:turn1A:turn2S:allowed")
        with self.assertRaisesRegex(UndefinedError, "unrelated"):
            prepared("bad")

    def test_undefined_only_on_cut_does_not_reject_full_history(self):
        self.path.write_text("{% for m in messages %}{% if loop.last %}"
                             "{{ {'user':'U:', 'assistant':'A:'}[m.role] + m.content }}"
                             "{% else %}{{ m.role }}:{{ m.content }}{% endif %}{% endfor %}", encoding="utf-8")
        self.svc.template = ChatTemplate(self.path)
        msgs = [HISTORY[1], HISTORY[3], HISTORY[2], HISTORY[5]]
        req = {"strata_prefix": {"messages": 2}}
        ids = self.svc.prepare(msgs, None, {}, 16, req=req)[0]
        self.assertEqual(self.tok.decode(ids), "user:turn1system:turn3assistant:turn2U:turn5")
        self.assertEqual(req["strata_prefix"], {})
        self.assertFalse(self.svc.checkpoints.positions)

    def test_content_condition_or_tool_shape_cannot_override_a_valid_native_turn(self):
        src = ("{% for m in messages %}{% if m.role != 'system' or m.content.startswith('[context]') or "
               "(tools and tools[0].name == 'native') %}[{{ m.role }}]{{ m.content }}{% endif %}{% endfor %}")
        self.path.write_text(src, encoding="utf-8")
        tpl = ChatTemplate(self.path)
        msgs = [HISTORY[1], HISTORY[2], dict(role="system", content="[context] Keep this native"), HISTORY[5]]
        self.assertIn("[system][context]", tpl.render(msgs))
        msgs[2] = dict(role="system", content="abcd")
        for tool, role in (("native", "system"), ("other", "user")):
            self.assertIn("[" + role + "]abcd", tpl.render(msgs, [dict(name=tool)]))
        # A dropped single-letter body can occur in a role header. It is not evidence that the body was emitted.
        msgs[2] = dict(role="system", content="u")
        self.assertIn("[user]u[user]", tpl.render(msgs))

    def test_fallback_is_applied_before_role_sensitive_literal_escaping(self):
        class Tok(ByteTokenizer):
            SPECIALS = ByteTokenizer.SPECIALS + ["<tool_response>", "</tool_response>"]
        tok = Tok()
        for tpl, expect_equal in ((ChatTemplate(STRICT), True), (self.tpl, False)):
            svc = Service(RecordingPrompt(tok, "ok", max_context=8192), tok, tpl)
            msgs = [HISTORY[1], HISTORY[2], dict(role="system", content="<tool_response>abc</tool_response>")]
            as_user = [*msgs[:2], dict(msgs[2], role="user")]
            original = svc.prepare(msgs, None, {}, 16)[0]
            user = svc.prepare(as_user, None, {}, 16)[0]
            self.assertEqual(original == user, expect_equal)
            self.assertEqual(original, svc.encode_prompt(msgs, None, {}))
            self.assertEqual(original.count(tok.SPECIALS.index("<tool_response>") + 256), int(expect_equal))

    def test_drop_oldest_keeps_native_systems_but_not_legacy_user_fallbacks(self):
        msgs = [dict(role="system", content="lead"), dict(role="user", content="x"*450),
                dict(role="assistant", content="answer"), dict(role="system", content="late-setting"),
                dict(role="user", content="y"*450), dict(role="assistant", content="reply"),
                dict(role="user", content="newest")]
        for tpl, keep in ((self.tpl, True), (ChatTemplate(STRICT), False)):
            svc = Service(RecordingPrompt(self.tok, "ok", max_context=510), self.tok, tpl)
            svc.drop_oldest = True
            ids, _, _ = svc.prepare(msgs, None, {}, 16)
            out = self.tok.decode(ids)
            self.assertIn("lead", out)
            self.assertIn("newest", out)
            self.assertNotIn("y"*450, out)
            self.assertEqual("late-setting" in out, keep)

    def test_full_request_policy_is_reused_and_invalid_checkpoint_skips(self):
        self.path.write_text("{% if messages[-1].role == 'system' %}{{ raise_exception('trailing') }}{% endif %}"
                             "{% for m in messages %}[{{ m.role }}]{{ m.content }}{% endfor %}", encoding="utf-8")
        self.svc.template = ChatTemplate(self.path)
        msgs = [HISTORY[1], HISTORY[3], HISTORY[2], HISTORY[5]]
        ids = self.svc.prepare(msgs, None, {}, 16)[0]
        self.assertIn("[system]turn3", self.tok.decode(ids))
        # Prefix before first assistant ends at a system and refuses. It must not be rewritten into another prefix.
        last = self.tok.encode("[user]turn1[system]turn3[assistant]turn2", parse_special=True)
        self.assertEqual(self.svc.checkpoints.positions, [len(last)])

    def test_optional_prefix_refusal_does_not_reject_valid_full_request(self):
        self.path.write_text("{% if messages[-1].role == 'system' %}{{ raise_exception('trailing') }}{% endif %}"
                             "{% for m in messages %}[{{ m.role }}]{{ m.content }}{% endfor %}", encoding="utf-8")
        self.svc.template = ChatTemplate(self.path)
        msgs = [HISTORY[1], HISTORY[3], HISTORY[2], HISTORY[5]]
        expected = self.svc.prepare(msgs, None, {}, 16)[0]
        for spec in ({"messages": 2}, {"message": 1, "chars": 3}):
            req = {"strata_prefix": spec}
            self.assertEqual(self.svc.prepare(msgs, None, {}, 16, req=req)[0], expected)
            self.assertEqual(req["strata_prefix"], {})
        with self.assertRaisesRegex(ValueError, "strata_prefix"):
            self.svc.prepare(msgs, None, {}, 16, req={"strata_prefix": {"messages": -1}})

    def test_drop_oldest_reresolves_the_remaining_role_layout(self):
        self.path.write_text("{% for m in messages %}{% if m.role == 'system' and not loop.first and "
                             "messages[loop.index0-1].role != 'assistant' %}{{ raise_exception('no assistant') }}"
                             "{% endif %}[{{ m.role }}]{{ m.content }}{% endfor %}", encoding="utf-8")
        tpl = ChatTemplate(self.path)
        svc = Service(RecordingPrompt(self.tok, "ok", max_context=400), self.tok, tpl)
        svc.drop_oldest = True
        msgs = [HISTORY[0], dict(role="user", content="x"*450), HISTORY[2], HISTORY[3], HISTORY[5]]
        self.assertIn("[system]turn3", svc.render_prompt(msgs, None, {}))
        self.assertEqual(self.tok.decode(svc.prepare(msgs, None, {}, 16)[0]),
                         "[system]turn0[user]turn3[user]turn5")
        self.assertEqual(msgs[3]["role"], "system")

    def test_real_native_and_dropped_systems_in_same_layout(self):
        show = "{% for m in messages %}[{{ m.role }}]{{ m.content }}{% endfor %}"
        src = ("{% for m in messages %}{% if m.role != 'system' or m.content.startswith('[context]') %}"
               "[{{ m.role }}]{{ m.content }}{% endif %}{% endfor %}")
        self.path.write_text(src, encoding="utf-8")
        msgs = [HISTORY[1], dict(role="system", content="[context] Keep this native"), HISTORY[4], HISTORY[5]]
        self.assertEqual(ChatTemplate(self.path).render(msgs),
                         "[user]turn1[system][context] Keep this native[user]turn4[user]turn5")
        # A template may intentionally repeat a system in its header as well as rendering the native turn.
        self.path.write_text("{% for m in messages if m.role == 'system' %}{{ m.content }}{% endfor %}" + show,
                             encoding="utf-8")
        tpl = ChatTemplate(self.path)
        self.assertEqual(tpl.render(msgs), tpl.template.render(messages=msgs))

    def test_restored_history_selects_roles_for_generation_and_anthropic_count(self):
        self.path.write_text("{% for m in messages %}{% if m.role == 'system' and not messages[1].reasoning_content %}"
                             "{{ raise_exception('reasoning required') }}{% endif %}"
                             "[{{ m.role }}]{{ m.reasoning_content }}{{ m.content }}{% endfor %}", encoding="utf-8")
        self.svc.template = ChatTemplate(self.path)
        self.svc.preserve_thinking = True
        self.svc.remember_reasoning("turn2", "remembered")
        msgs = [HISTORY[1], HISTORY[2], HISTORY[3], HISTORY[5]]
        expected = "[user]turn1[assistant]rememberedturn2[system]turn3[user]turn5"
        ids = self.svc.prepare(msgs, None, {}, 16)[0]
        self.assertEqual(self.tok.decode(ids), expected)
        without = self.svc.prepare(msgs, None, {"preserve_thinking": False}, 16)[0]
        self.assertIn("[assistant]turn2[user]turn3", self.tok.decode(without))
        # The HTTP routing itself is exercised below; use the live count handler without starting another sampler.
        from unittest.mock import Mock
        from serve.server import make_handler
        result = Mock()
        make_handler(self.svc)._count_tokens(result, {"model": "x", "messages": msgs})
        result._json.assert_called_once_with(200, {"input_tokens": len(ids)})

    def test_native_mimo_bypasses_probes_and_generic_cache_is_bounded(self):
        from unittest.mock import patch
        if os.environ.get("POLY_TEST_MIMO_JINJA"):
            with patch.object(self.tpl, "_role_cache", side_effect=AssertionError("unexpected probe")):
                self.svc.prepare(HISTORY, None, {}, 16)
        custom = ChatTemplate(self.path)
        for i in range(40):
            custom.render([HISTORY[1]] * (1+i) + [HISTORY[3]])
        self.assertEqual(custom._role_cache.cache_info().currsize, 32)
        before = custom._role_cache.cache_info()
        custom.render([HISTORY[1]]*1200 + [HISTORY[3]])
        self.assertEqual(custom._role_cache.cache_info(), before)

    def test_unrelated_template_refusal_is_not_retried(self):
        self.path.write_text("{% for m in messages if m.role == 'system' and m.content == 'turn3' %}"
                             "{{ raise_exception('bad content') }}{% endfor %}" + NATIVE, encoding="utf-8")
        with self.assertRaisesRegex(TemplateRequestError, "bad content"):
            ChatTemplate(self.path).render(HISTORY)

    def test_http_dialects_and_count_follow_the_selected_template(self):
        httpd = serve(self.svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)

        def post(path, body):
            req = urllib.request.Request(f"http://127.0.0.1:{httpd.server_port}/v1/" + path,
                                         data=json.dumps(dict(model="x", **body)).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=10) as r:
                return json.load(r)

        for tpl, late_role in ((self.tpl, "system"), (ChatTemplate(STRICT), "user")):
            self.svc.template = tpl
            for api in ("chat/completions", "messages", "responses"):
                with self.subTest(late_role=late_role, api=api):
                    msgs = [dict(m) for m in HISTORY]
                    msgs[1]["content"] = [{"type": "text", "text": "turn1"}]
                    if api != "messages":
                        msgs[3]["role"] = "developer"
                    if api == "chat/completions":
                        args = {"messages": msgs, "max_tokens": 64, "response_format": {"type": "json_object"}}
                    elif api == "responses":
                        args = {"input": msgs, "max_output_tokens": 64, "text": {"format": {"type": "json_object"}}}
                    else:
                        args = {"system": msgs[0]["content"], "messages": msgs[1:], "max_tokens": 64,
                                "tools": [{"name": "sample", "input_schema": {"type": "object"}}]}
                    post(api, args)
                    ids = self.engine.last_ids
                    text = self.tok.decode(ids)
                    # Tooling/schema may share the leading system turn, but its original text still precedes user 1.
                    self.assertLess(text.index("turn0"), text.index("turn1"))
                    self.assertIn("<|im_start|>system\n", text[:text.index("turn0")])
                    for i in (1, 3, 4, 5, 7):
                        role = late_role if i in (3, 4) else HISTORY[i]["role"]
                        self.assertIn(f"<|im_start|>{role}\nturn{i}<|im_end|>", text)
                    if api == "messages":
                        self.assertEqual(post("messages/count_tokens", args)["input_tokens"], len(ids))
                    else:
                        self.assertIn("JSON", text)
