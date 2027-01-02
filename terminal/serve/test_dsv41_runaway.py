"""Native DS4 loop guard finish vs API token limit; exercise the real pipe and HTTP parser."""
import concurrent.futures
import json
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

from serve import dsml, frontend, server
from serve.test_dsv41_first_think_end import NonSpecialThinkTokenizer

THOUGHT = "repeated draft " * 4
ANSWER = "Actual final answer."
END = "</think>"
BRIDGE = server.REASONING_WRAP_UP
TRANSITION = BRIDGE.split(END)[0]
FORCE = '<｜DSML｜ calls>\n<｜DSML｜ invoke name="lookup">\n'
CALL_TAIL = ('<｜DSML｜ parameter name="city" string="true">Berlin</｜DSML｜ parameter>\n'
             '</｜DSML｜ invoke>\n</｜DSML｜ calls>')

# The host detector itself is tested in engine/tests/dsv41/ds4_sched_test.cpp.
# This fake emits the native protocol's already-detected guard result, not a heuristic.
WORKER = r'''
import sys, json
cases, end, bridge, force, stop, slots, log = json.loads(sys.argv[1])
if slots == 1:
    print("INFO dsv41_checkpoints=1 dsv41_cache_prompt=1", flush=True)
print("READY 131072 stop" + (f" multi={slots}" if slots > 1 else ""), flush=True)
for line in sys.stdin:
    if line.startswith("QUIT"):
        break
    if not line.startswith("GEN "):
        continue
    f = line.split()
    limit = int(f[1])
    ids = list(map(int, f[-1].split(",")))
    rid = next((v.split("=")[1] for v in f if v.startswith("rid=")), "")
    tag = " " + rid if rid else ""
    payload = bytes(t if 0 <= t < 256 else 0 for t in ids)
    name = next((k for k in cases if k.encode() in payload), "CASE_GUARD")
    thought, first_finish, answer, second_finish = cases[name]
    is_resume = any(ids[-len(thought+suffix):] == thought+suffix for suffix in (bridge, end, bridge+force))
    toks, finish = (answer, second_finish) if is_resume else (thought, first_finish)
    if finish == "stop":
        toks = toks + stop
    if len(toks) >= limit:
        toks, finish = toks[:limit], "length"
    with open(log, "a") as file:
        file.write(json.dumps({"name": name, "ids": ids, "limit": limit, "resume": is_resume,
                               "rid": rid, "finish": finish, "opts": f[2:-1]}) + "\n")
    for t in toks:
        print(f"T{tag} {t}", flush=True)
    print(f"DONE{tag} {len(toks)} {len(ids)} 1.0 1.0 {finish} 0 0 0 0 0", flush=True)
'''


class RunawayHttp(unittest.TestCase):
    def start(self, slots=1):
        tok = self.tok = NonSpecialThinkTokenizer()
        enc = lambda x: tok.encode(x, parse_special=True)
        self.end = enc(END)
        self.bridge = enc(BRIDGE)
        self.force = enc(FORCE)
        self.stop = enc(server.IM_END)
        self.thought = enc(THOUGHT)
        self.answer = enc(ANSWER)
        cases = {
            "CASE_GUARD": [self.thought, "runaway", self.answer, "stop"],
            "CASE_OLD": [self.thought, "length", self.answer, "stop"],
            "CASE_FINAL": [enc(THOUGHT+END+ANSWER), "runaway", [], "stop"],
            "CASE_AGAIN": [self.thought, "runaway", self.answer, "runaway"],
            "CASE_FORCE": [self.thought, "runaway", enc(CALL_TAIL), "stop"],
            "CASE_TOOL": [enc(THOUGHT+'\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="lookup">\n'), "runaway", [], "stop"],
            "CASE_EOS": [self.thought, "stop", [], "stop"],
            "CASE_EMPTY": [self.thought, "runaway", [], "stop"],
            "CASE_LITERAL": [enc(THOUGHT+'The marker is "'+END+'" in a quote.'), "runaway", self.answer, "stop"],
            "CASE_LONG": [enc("x" * 3303), "runaway", self.answer, "stop"],
        }
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        script = Path(tmp.name)/"worker.py"
        script.write_text(WORKER, encoding="utf-8")
        self.log = Path(tmp.name)/"requests.log"
        real = server.subprocess.Popen
        with mock.patch.object(server.subprocess, "Popen", lambda cmd, **kw: real(
                [sys.executable, str(script), json.dumps([cases, self.end, self.bridge, self.force, self.stop, slots, str(self.log)])], **kw)):
            self.engine = server.StrataEngine("strata-dsv41", [])
        self.addCleanup(self.engine.unload)
        self.svc = server.Service(self.engine, tok, frontend.ChatTemplate(dsml.FIXTURE_TEMPLATE),
                                  model_name="deepseek41")
        self.svc.set_family("deepseek41")
        self.svc.repeat_stop_tokens = 0       # specifically exercise the native detector
        self.addCleanup(frontend.use_family, None)
        self.httpd = server.serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1/chat/completions"

    def rows(self):
        return [json.loads(x) for x in self.log.read_text().splitlines()]

    def chat(self, name, stream=False, max_tokens=300, **extra):
        body = {"messages": [{"role": "user", "content": name}],
                "reasoning_effort": "high", "max_tokens": max_tokens, "stream": stream,
                "stream_options": {"include_usage": True}, **extra}
        request = urllib.request.Request(self.url, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=30) as reply:
            if not stream:
                obj = json.load(reply)
                c = obj["choices"][0]
                msg = c["message"]
                return msg.get("reasoning_content") or "", msg.get("content") or "", c["finish_reason"], obj["usage"]
            chunks = [json.loads(line[5:]) for line in reply if line.startswith(b"data:") and line.strip() != b"data: [DONE]"]
        r, c, f, u = "", "", None, None
        for ch in chunks:
            u = ch.get("usage") or u
            for choice in ch.get("choices", []):
                d = choice["delta"]
                r += d.get("reasoning_content") or ""
                c += d.get("content") or ""
                f = choice.get("finish_reason") or f
        return r, c, f, u

    def assert_recovery(self, rows, out, thought=THOUGHT, cap=300, finish="stop", short=False):
        self.assertEqual(out[:3], (thought + ("" if short else TRANSITION), ANSWER, finish))
        self.assertEqual(len(rows), 2)
        a,b = rows
        thought_ids = self.tok.encode(thought, parse_special=True)
        suffix = self.end if short else self.bridge
        self.assertEqual(b["ids"], a["ids"]+thought_ids+suffix)
        self.assertEqual(b["limit"], cap-len(thought_ids)-len(suffix))
        self.assertEqual(out[3]["prompt_tokens"], len(a["ids"]))
        self.assertLessEqual(out[3]["completion_tokens"], cap)

    def test_stop_diagnostic_reports_native_guard(self):
        self.start()
        for case, expected in (
                ("CASE_OLD", "runaway_guard_hits=0 runaway_guard_retried=False runaway_guard_terminal=False"),
                ("CASE_GUARD", "runaway_guard_hits=1 runaway_guard_retried=True runaway_guard_terminal=False"),
                ("CASE_FINAL", "runaway_guard_hits=1 runaway_guard_retried=False runaway_guard_terminal=True"),
                ("CASE_AGAIN", "runaway_guard_hits=2 runaway_guard_retried=True runaway_guard_terminal=True")):
            with self.subTest(case=case), mock.patch("builtins.print") as output:
                self.chat(case)
                lines = [str(call.args[0]) for call in output.call_args_list if call.args]
                final = [line for line in lines if "stop diagnostic final:" in line]
                self.assertEqual(len(final), 1)
                self.assertIn(expected, final[0])

    def test_solo_http_stream_and_nonstream(self):
        self.start()
        for stream in (False, True):
            start=len(self.rows()) if self.log.exists() else 0
            out=self.chat("CASE_GUARD", stream)
            self.assert_recovery(self.rows()[start:], out)

    def test_parallel_http_rid_and_legacy_length_isolation(self):
        self.start(2)
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            guard=pool.submit(self.chat,"CASE_GUARD",True)
            old=pool.submit(self.chat,"CASE_OLD",False)
            out=guard.result()
            legacy=old.result()
        rows=self.rows()
        self.assert_recovery([r for r in rows if r["name"]=="CASE_GUARD"],out)
        self.assertEqual(legacy[:3],(THOUGHT,"","length"))
        self.assertEqual(len({r["rid"] for r in rows}),3)

    def test_real_length_final_runaway_no_repeat_and_old_eos(self):
        self.start()
        for name, result in (
                ("CASE_OLD", (THOUGHT,"","length")),
                ("CASE_FINAL", (THOUGHT,ANSWER,"length")),
                ("CASE_AGAIN", (THOUGHT+TRANSITION,ANSWER,"length"))):
            before=len(self.rows()) if self.log.exists() else 0
            self.assertEqual(self.chat(name,True)[:3],result)
            self.assertEqual(len(self.rows())-before,2 if name=="CASE_AGAIN" else 1)
        before=len(self.rows())
        # Real EOS is unchanged, including DS4's pre-existing ordinary reasoning fallback.
        self.assertEqual(self.chat("CASE_EOS",True)[2],"stop")
        self.assertEqual(len(self.rows()),before+1)

    def test_exact_logged_count_and_remaining_budget(self):
        self.start()
        # 3303 byte tokens, 10000 total: subtract bridge and native delimiter exactly.
        out=self.chat("CASE_LONG",False,max_tokens=10000)
        self.assert_recovery(self.rows(),out,thought="x"*3303,cap=10000)

    def test_no_room_and_pending_tool(self):
        self.start()
        self.assertEqual(self.chat("CASE_GUARD",True,max_tokens=len(self.thought)+len(self.end))[:3],
                         (THOUGHT,"","length"))
        tools=[{"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}]
        before=len(self.rows())
        out=self.chat("CASE_TOOL",True,tools=tools)
        self.assertEqual(out[2],"length")
        self.assertEqual(len(self.rows()),before+1)

    def test_short_budget_uses_bare_native_close(self):
        self.start()
        cap=len(self.thought)+len(self.end)+len(self.answer)+len(self.stop)+2
        out=self.chat("CASE_GUARD",True,max_tokens=cap)
        self.assert_recovery(self.rows(),out,cap=cap,short=True)

    def test_quoted_literal_is_preserved_in_reasoning_default(self):
        self.start()
        thought=THOUGHT+'The marker is "'+END+'" in a quote.'
        out=self.chat("CASE_LITERAL",True)
        self.assert_recovery(self.rows(),out,thought=thought)

    def test_eos_after_forced_close_never_copies_reasoning_to_content(self):
        self.start()
        for stream in (False, True):
            out=self.chat("CASE_EMPTY",stream)
            self.assertEqual(out[:3],(THOUGHT+TRANSITION,"","length"))
        self.assertEqual(len(self.rows()),4)

    def test_forced_tool_call_after_guard_preserves_native_tool_prefix(self):
        self.start()
        ids=self.tok.encode("CASE_FORCE")
        tools=[{"name":"lookup","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}]
        events=list(self.svc.run(ids,True,tools,500,{},threading.Event(),force=FORCE))
        calls=[e.call for k,e in events if k=="event" and e.kind=="tool_call"]
        self.assertEqual([(c.name,c.arguments) for c in calls],[("lookup",{"city":"Berlin"})])
        a,b=self.rows()
        self.assertEqual(b["ids"],ids+self.thought+self.bridge+self.force)
        self.assertEqual("".join(e.text for k,e in events if k=="event" and e.kind=="reasoning"),
                         THOUGHT+TRANSITION)
        self.assertEqual("".join(e.text for k,e in events if k=="event" and e.kind=="content"),"")

    def test_native_continue_preserves_existing_reasoning_prefix(self):
        self.start()
        for stream in (False,True):
            messages=[{"role":"user","content":"CASE_GUARD"},
                      {"role":"assistant","content":"","reasoning_content":"Existing hidden draft"}]
            before=len(self.rows()) if self.log.exists() else 0
            out=self.chat("CASE_GUARD",stream,messages=messages,continue_final_message=True,
                          add_generation_prompt=False)
            rows=self.rows()[before:]
            self.assert_recovery(rows,out)
            self.assertTrue(self.tok.decode(rows[0]["ids"]).endswith("<think>Existing hidden draft"))

    def test_semantic_checkpoint_marks_not_reissued_on_continuation(self):
        self.start()
        ids=self.tok.encode("CASE_GUARD")
        cancel=threading.Event()
        cancel._dsv41_checkpoint_plan=(ids,(2,4),None)
        events=list(self.svc.run(ids,True,None,300,{},cancel))
        self.assertEqual(events[-1][1]["finish"],"stop")
        a,b=self.rows()
        self.assertIn("dck=2,4",a["opts"])
        self.assertFalse(any(o.startswith("dck=") for o in b["opts"]))
        self.assertEqual(b["ids"],ids+self.thought+self.bridge)
        self.assertIsNone(cancel._dsv41_checkpoint_plan)
        before=len(self.rows())
        events=list(self.svc.run(ids,True,None,300,{"cache_prompt":False},threading.Event()))
        self.assertEqual(events[-1][1]["finish"],"stop")
        for r in self.rows()[before:]:
            self.assertIn("dck=off",r["opts"])

    def test_raw_and_thinking_disabled_never_resume(self):
        self.start()
        for thinking,raw in ((False,False),(True,True)):
            before=len(self.rows()) if self.log.exists() else 0
            events=list(self.svc.run(self.tok.encode("CASE_GUARD"),thinking,None,300,{},threading.Event(),raw=raw))
            self.assertEqual(events[-1][1]["finish"],"length")
            self.assertEqual(len(self.rows()),before+1)

    def test_cancel_after_native_done_prevents_retry(self):
        self.start()
        cancel=threading.Event()
        real=self.engine.generate
        def generate(*args, **kwargs):
            yield from real(*args, **kwargs)
            cancel.set()
        with mock.patch.object(self.engine,"generate",generate):
            done=list(self.svc.run(self.tok.encode("CASE_GUARD"),True,None,300,{},cancel))[-1][1]
        self.assertEqual(done["finish"],"cancel")
        self.assertEqual(len(self.rows()),1)


if __name__ == "__main__":
    unittest.main()
