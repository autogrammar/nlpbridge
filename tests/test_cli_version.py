"""CLI version introspection tests for nlbridge / nlpbridge."""

from __future__ import annotations

import contextlib
import io
import os
import subprocess
import sys
import unittest
from pathlib import Path

from nlbridge import __version__
from nlbridge.cli import main

PYTHON_ROOT = Path(__file__).resolve().parent.parent / "python"


class CliVersionTests(unittest.TestCase):
    """Verify `--version` / `-V` flags via `nlbridge.cli:main` and subprocess."""

    def test_cli_version_flags(self) -> None:
        """`nlbridge --version` and `-V` exit 0 and print the package version."""
        for flag in ("--version", "-V"):
            with self.subTest(flag=flag):
                stdout = io.StringIO()
                with self.assertRaises(SystemExit) as exc_info:
                    with contextlib.redirect_stdout(stdout):
                        main([flag])
                self.assertEqual(exc_info.exception.code, 0)
                self.assertTrue(stdout.getvalue().strip().endswith(f" {__version__}"))

    def test_cli_version_subprocess(self) -> None:
        """Running `nlbridge.cli:main(['--version'])` in a subprocess exits 0."""
        env = {
            **os.environ,
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": str(PYTHON_ROOT),
        }
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                "import sys; from nlbridge.cli import main; sys.exit(main(['--version']))",
            ],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        self.assertEqual(proc.returncode, 0)
        self.assertTrue(proc.stdout.strip().endswith(f" {__version__}"))
