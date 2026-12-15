"""Model-free checks for the Windows engine builder."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import build_engines as builder


class BuilderTests(unittest.TestCase):
    def test_worktree_paths_and_branches(self):
        result = builder.worktrees("worktree C:/path with spaces/repo\nbranch refs/heads/example/test\n\n")
        self.assertEqual(result["example/test"], Path("C:/path with spaces/repo"))

    def test_install_rolls_back_after_second_replace_fails(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            a, b, x, y = (root / n for n in ("a", "b", "x", "y"))
            for path, data in ((a, b"new a"), (b, b"new b"), (x, b"old x"), (y, b"old y")):
                path.write_bytes(data)
            replace = builder.os.replace
            count = 0

            def failing_replace(src, dst):
                nonlocal count
                count += 1
                if count == 2:
                    raise OSError("simulated installation failure")
                return replace(src, dst)

            with patch.object(builder.os, "replace", side_effect=failing_replace):
                with self.assertRaises(OSError):
                    builder.install_files([(a, x), (b, y)], root / "backup")
            self.assertEqual(x.read_bytes(), b"old x")
            self.assertEqual(y.read_bytes(), b"old y")

    def test_include_prefix(self):
        header = Path("C:/test/header.hpp")
        output = b"prefix:  C:\\test\\header.hpp\r\n"
        self.assertEqual(builder.include_prefix(output, header), b"prefix:  ")


if __name__ == "__main__":
    unittest.main()
