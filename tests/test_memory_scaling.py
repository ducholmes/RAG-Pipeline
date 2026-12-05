"""Measure native/Python RSS in isolated model-free full-pipeline processes."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("numpy", "faiss", "psutil")), "requires index extra and psutil for RSS measurement")
class MemoryScalingTests(unittest.TestCase):
    def test_twenty_times_more_passages_does_not_retain_entire_index_or_corpus(self):
        results = []
        root = Path(__file__).resolve().parents[1]
        for count in (10000, 200000):
            completed = subprocess.run([sys.executable, "-B", "-m", "tests.memory_probe", "--count", str(count)],
                                       cwd=root, env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
                                       capture_output=True, text=True, timeout=120)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            results.append(json.loads(completed.stdout))
        # SQLite page caches fill up to their fixed limits. A global 200k x 256
        # float32 index alone would add ~195 MiB, before IDs and passage text.
        growth = results[1]["peak_rss_mib"] - results[0]["peak_rss_mib"]
        self.assertLess(growth, 96, results)


if __name__ == "__main__":
    unittest.main()
