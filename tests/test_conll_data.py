import hashlib
import tempfile
import unittest
from pathlib import Path

from sparc.conll_data import diagnostic_pairs, load_diagnostic, prepare_diagnostic

HEADER = (
    "Lexical Semantics\tPredicate-Argument Structure\tLogic\tKnowledge\tDomain\t"
    "Premise\tHypothesis\tLabel\n"
)


def pair(left, right, labels=("entailment", "neutral"), logic="Negation"):
    return (
        f"\t\t{logic}\t\tArtificial\t{left}\t{right}\t{labels[0]}\n"
        f"\t\t{logic}\t\tArtificial\t{right}\t{left}\t{labels[1]}\n"
    )


class ConllDataTest(unittest.TestCase):
    def test_exact_duplicate_deduplicated_and_conflicting_pair_excluded(self):
        raw = (
            HEADER
            + pair("A", "B")
            + pair("A", "B")
            + pair("C", "D", ("neutral", "neutral"))
            + pair("C", "D", ("contradiction", "contradiction"))
        ).encode()
        samples, audit, tags = diagnostic_pairs(raw)
        self.assertEqual(len(samples), 2)
        self.assertEqual(samples[0]["group_id"], samples[1]["group_id"])
        self.assertEqual(audit["exact_duplicate_pair_indices"], [1])
        self.assertEqual(audit["conflicting_pair_indices"], [2, 3])
        self.assertEqual(tags[samples[0]["group_id"]]["coarse"]["Logic"], ["Negation"])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "diagnostic.tsv"
            source.write_bytes(raw)
            manifest = prepare_diagnostic(
                root / "selected", source, hashlib.sha256(raw).hexdigest()
            )
            self.assertEqual(manifest["independent_groups"], 1)
            self.assertEqual(load_diagnostic(root / "selected")[0], samples)

    def test_reverse_direction_and_frozen_source_required(self):
        raw = (HEADER + pair("A", "B")).encode()
        broken = raw.replace(b"B\tA\tneutral", b"B\tC\tneutral")
        with self.assertRaisesRegex(ValueError, "reverse directions"):
            diagnostic_pairs(broken)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "diagnostic.tsv"
            source.write_bytes(raw)
            with self.assertRaisesRegex(ValueError, "source hash"):
                prepare_diagnostic(root / "selected", source)


if __name__ == "__main__":
    unittest.main()
