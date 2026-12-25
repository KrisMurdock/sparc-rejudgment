import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from sparc.logger import Logger


class LoggerLocationTests(unittest.TestCase):
    def test_nested_project_uses_repository_relative_call_site(self):
        source = Path(__file__).resolve()
        repository = next(
            (parent for parent in source.parents if (parent / ".git").exists()),
            source.parent.parent,
        )
        relative = source.relative_to(repository).as_posix()
        with tempfile.TemporaryDirectory() as directory:
            logger = Logger(Path(directory), {"LOG_COLOR": "never"})
            with contextlib.redirect_stdout(io.StringIO()) as output:
                logger.info("Nested project location check")
            logged = logger.path.read_text()
            self.assertIn(f"[{relative}:", logged)
            self.assertEqual(output.getvalue(), logged)


if __name__ == "__main__":
    unittest.main()
