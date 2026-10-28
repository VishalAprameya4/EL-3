"""
Shared pipeline orchestration utilities: subprocess execution with real-time streaming
and evaluation audit sampling.
"""

import logging
import os
import subprocess
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


def run_command_stream(cmd: List[str], cwd: Optional[str] = None) -> None:
    """
    Executes a subprocess command and streams its stdout/stderr in real time.
    Raises CalledProcessError if returncode != 0.
    """
    logger.info("Executing: %s", " ".join(cmd))
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.stdout:
        for line in iter(proc.stdout.readline, ""):
            print(line, end="")
        proc.stdout.close()
    return_code = proc.wait()
    if return_code != 0:
        raise subprocess.CalledProcessError(return_code, cmd)
