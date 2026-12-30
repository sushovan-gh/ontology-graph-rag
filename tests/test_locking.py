"""Verify that benchmark processes serialize access to the local model server."""

import fcntl
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CODE = """
from pathlib import Path
from ontology_graph_rag import benchmark

def fake(*args):
    print("entered")

benchmark._run_locked = fake
benchmark.run(benchmark.RunOptions(Path("unused"), Path("unused")))
"""


@unittest.skipUnless(
    sys.platform.startswith("linux") and shutil.which("flock"),
    "Inherited flock descriptors are detected on Linux",
)
class LockingTests(unittest.TestCase):
    def test_outer_flock_does_not_deadlock_and_other_runs_wait(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bench.lock"
            env = dict(os.environ, BENCH_LOCK_FILE=str(path), PYTHONPATH=str(ROOT / "src"))
            result = subprocess.run(
                ["flock", str(path), sys.executable, "-c", CODE],
                env=env,
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
            )
            self.assertIn("entered", result.stdout)
            with path.open("ab") as lock:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaises(subprocess.TimeoutExpired):
                    subprocess.run(
                        [sys.executable, "-c", CODE],
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=1,
                    )
