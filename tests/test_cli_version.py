"""CLI version introspection tests for nlbridge / nlpbridge."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from nlbridge import __version__
from nlbridge.cli import main

PYTHON_ROOT = Path(__file__).resolve().parent.parent / "python"


@pytest.mark.parametrize("flag", ["--version", "-V"])
def test_cli_version_flag(capsys: pytest.CaptureFixture[str], flag: str) -> None:
    """`nlbridge --version` / `-V` exits 0 and prints the package version."""
    with pytest.raises(SystemExit) as exc_info:
        main([flag])
    assert exc_info.value.code == 0
    captured = capsys.readouterr()
    assert captured.out.strip().endswith(f" {__version__}")


def test_cli_version_subprocess() -> None:
    """Running `nlbridge.cli:main(['--version'])` in a subprocess exits 0 and prints version."""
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
    assert proc.returncode == 0
    assert proc.stdout.strip().endswith(f" {__version__}")
