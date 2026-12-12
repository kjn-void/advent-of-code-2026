#!/usr/bin/env python3
"""Exercise the privacy hooks and test-log policy with synthetic data only."""

import os
from pathlib import Path
import runpy
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
SCAN = HERE.parent / "check-privacy.py"
check_log = runpy.run_path(str(HERE / "check-tests.py"))["check"]


class PrivacyTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        # When invoked from a hook, inherited Git variables point at the user's index.
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        self.git("init", "--quiet")
        self.git("config", "user.email", "test@example.invalid")
        self.git("config", "user.name", "Local test")
        self.git("config", "core.hooksPath", "/dev/null")
        self.git("config", "commit.gpgSign", "false")

    def git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.folder, env=self.env).decode().strip()

    def stage(self, filename, content):
        path = self.folder / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        self.git("add", "-f", "--", filename)

    def scan(self, *args):
        return subprocess.run([SCAN, *args], cwd=self.folder, env=self.env, text=True, capture_output=True)

    def test_private_paths(self):
        for name in (".aoc-session", "input/2026/day01.txt", "elsewhere/input/day03.txt", ".env"):
            with self.subTest(name=name):
                self.stage(name, "private data")
                self.assertIn("private or generated", self.scan("--staged").stderr)
                self.git("rm", "--cached", "--quiet", name)

    def test_checks_index_and_intermediate_commits_without_leaking_values(self):
        self.stage("file", "safe")
        self.assertEqual(self.scan("--staged").returncode, 0)
        self.git("commit", "-qm", "Start clean")
        start = self.git("rev-parse", "HEAD")
        for value in ("session=" + "a" * 24, "AOC_SESSION='" + "z" * 30 + "'", "53616c7465645f5f" + "0" * 32):
            self.stage("file", value)
            (self.folder / "file").write_text("safe")
            result = self.scan("--staged")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("possible credential", result.stderr)
            self.assertNotIn(value, result.stdout + result.stderr)
        self.git("commit", "-qm", "Introduce synthetic value")
        self.stage("file", "safe")
        self.git("commit", "-qm", "Remove it")
        self.assertEqual(self.scan("--staged").returncode, 0)
        self.assertIn("possible credential", self.scan("--range", start, "HEAD").stderr)


class SkipTests(unittest.TestCase):
    def test_only_missing_inputs_may_skip(self):
        summary = "✔ Test run with 2 tests in 1 suite passed after 1 second."
        permitted = '➜ Test real() skipped: "input/2026/day12.txt not downloaded"'
        self.assertIn("missing personal inputs: 1", check_log(permitted + "\n" + summary))
        for line in ("➜ Test example() skipped.", '➜ Suite "Day" skipped: "no Metal device"'):
            with self.assertRaises(ValueError):
                check_log(line + "\n" + summary)
        for log in ("", "✔ Test run with 0 tests passed", "✘ Test run with 2 tests failed"):
            with self.assertRaises(ValueError):
                check_log(log)


if __name__ == "__main__":
    unittest.main()
