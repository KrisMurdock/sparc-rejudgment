import tomllib
import unittest
from pathlib import Path

from sparc import __version__
from sparc.runner import provenance


class PackageTest(unittest.TestCase):
    def test_version_matches_pyproject(self):
        root = Path(__file__).resolve().parent.parent
        metadata = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertEqual(__version__, metadata["project"]["version"])

    def test_provenance_reports_source_hash(self):
        report = provenance()
        self.assertEqual(set(report), {"git_sha", "git_dirty", "source_sha256"})
        self.assertIsInstance(report["git_dirty"], bool)
        self.assertRegex(report["source_sha256"], r"^[0-9a-f]{64}$")
        self.assertTrue(report["git_sha"] == "unavailable" or len(report["git_sha"]) >= 7)


if __name__ == "__main__":
    unittest.main()
