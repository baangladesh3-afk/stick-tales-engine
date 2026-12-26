"""Smoke tests: the package imports, the example story is well-formed,
and the CLI answers --help. Run with: python -m unittest discover -s tests
"""

import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import stick_tales  # noqa: E402


class TestSmoke(unittest.TestCase):
    def test_version_is_set(self):
        self.assertRegex(stick_tales.__version__, r"^\d+\.\d+\.\d+$")

    def test_example_story_is_well_formed(self):
        story = json.loads((ROOT / "examples" / "story.json").read_text())
        self.assertTrue(story["title"])
        self.assertGreaterEqual(len(story["characters"]), 1)
        times = [beat["t"] for beat in story["beats"]]
        self.assertEqual(times, sorted(times), "story beats must be in time order")
        self.assertLessEqual(times[-1], story["format"]["duration_seconds"])

    def test_cli_help(self):
        result = subprocess.run(
            [sys.executable, "-m", "stick_tales", "--help"],
            cwd=ROOT, capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--preview", result.stdout)


if __name__ == "__main__":
    unittest.main()
