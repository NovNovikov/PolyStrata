"""Exercise the Windows launcher using a fake engine and fake benchmark arms."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]

FAKE_SCRIPT = r'''
import json, os, pathlib, sys
a = sys.argv[1:]
out = pathlib.Path(a[a.index('--out') + 1])
seed = pathlib.Path(a[a.index('--initial-profile') + 1])
assert seed.read_bytes() == b'profile snapshot'
out.mkdir(parents=True, exist_ok=False)
ids = {'prefix': [1,2], 'tails': {'words': [3], 'technical': [4]}}
if os.environ.get('DS4_FAKE_MISMATCH') == '1' and out.name == '03-yoco-off': ids['prefix'] = [9]
(out / 'input-ids.json').write_text(json.dumps(ids), encoding='utf-8')
(out / 'args.json').write_text(json.dumps(a), encoding='utf-8')
'''


@unittest.skipUnless(os.name == "nt", "Windows batch launcher")
class LauncherTest(unittest.TestCase):
    def run_launcher(self, mismatch):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shutil.copyfile(ROOT / "BENCH-DS4-PREFILL-DIAG.bat", root / "bench.bat")
            scripts = root / ".venv" / "Scripts"
            scripts.mkdir(parents=True)
            shutil.copyfile(sys._base_executable, scripts / "python.exe")
            (root / ".venv" / "pyvenv.cfg").write_text("home = " + sys.base_prefix + "\n", encoding="utf-8")
            (root / "tools").mkdir()
            (root / "tools" / "ds4_prefill_diagnose.py").write_text(FAKE_SCRIPT, encoding="utf-8")
            engine = root / "engines" / "strata-upstream" / "build-ds4-prefill-diag-129"
            engine.mkdir(parents=True)
            (engine / "strata-dsv41.exe").write_bytes(b"not an executable; fake script never launches it")
            pack = root / "pack"
            pack.mkdir()
            (pack / "expert-profile.bin").write_bytes(b"profile snapshot")
            (root / "strata-deepseek-v4.1-1214-gsq-rco-iq1-m.json").write_text(
                json.dumps({"args": ["--pack", str(pack)]}), encoding="utf-8")
            result_base = root / "results"
            result_base.mkdir()
            env = os.environ.copy()
            env["DS4_DIAG_RESULTS_BASE"] = str(result_base)
            env["PATH"] = str(sys.base_prefix) + os.pathsep + env.get("PATH", "")
            env["DS4_FAKE_MISMATCH"] = "1" if mismatch else "0"
            proc = subprocess.run(["cmd.exe", "/d", "/c", str(root / "bench.bat")], input="\n", text=True,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, timeout=30,
                                  encoding="utf-8", errors="replace")
            if "is already running" in proc.stdout:
                self.skipTest("A real model engine is running; launcher refuses to start")
            dirs = list(result_base.glob("ds4-prefill-diag-*"))
            self.assertEqual(len(dirs), 1, proc.stdout)
            run = dirs[0]
            self.assertEqual((pack / "expert-profile.bin").read_bytes(), b"profile snapshot")
            if mismatch:
                self.assertNotEqual(proc.returncode, 0, proc.stdout)
                self.assertIn("Input token IDs differ", proc.stdout)
                self.assertFalse((run / "04-prefetch-off").exists())
            else:
                self.assertEqual(proc.returncode, 0, proc.stdout)
                for name, flag in (("01-baseline", None), ("02-profile", "--profile"),
                                   ("03-yoco-off", "--yoco-off"), ("04-prefetch-off", "--spec-prefetch-off"),
                                   ("05-cache-off", "--no-expert-cache")):
                    args = json.loads((run / name / "args.json").read_text())
                    if name == "01-baseline":
                        self.assertNotIn("--engine-diag", args)
                        self.assertNotIn("--profile", args)
                    else:
                        self.assertIn("--engine-diag", args)
                    if flag: self.assertIn(flag, args)

    def test_complete_fake_run(self):
        self.run_launcher(False)

    def test_different_token_ids_stop_later_arms(self):
        self.run_launcher(True)


if __name__ == "__main__":
    unittest.main()
