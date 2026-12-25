"""Prepare the author's full GLUE NLI diagnostic set without model calls."""

import csv
import hashlib
import io
from pathlib import Path

from .client import canonical
from .datasets import ANLI_OPTIONS, load

SOURCE_URL = "https://dl.fbaipublicfiles.com/glue/data/diagnostic-full.tsv"
SOURCE_SHA256 = "f3e30cb6e5b8f229c0883f3da66d7378c6f037a5c89be9ca7d33929ab3333115"
SELECTED_SHA256 = "9bb7072d4ef4f221ea0895e03d364cf734efdb45bdaab98101ada76e28b2bffd"
TAG_FIELDS = ("Lexical Semantics", "Predicate-Argument Structure", "Logic", "Knowledge")
FIELDS = (*TAG_FIELDS, "Domain", "Premise", "Hypothesis", "Label")


def diagnostic_pairs(raw: bytes) -> tuple[list[dict], dict, dict]:
    if len(raw) > 1_000_000:
        raise ValueError("GLUE diagnostic source exceeds the bounded size")
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig")), delimiter="\t"))
    if not rows or len(rows) % 2 or set(rows[0]) != set(FIELDS):
        raise ValueError("GLUE diagnostic requires paired rows and the full tagged schema")
    unique = {}
    excluded = set()
    exact_duplicates = []
    conflicting_duplicates = []
    for offset in range(0, len(rows), 2):
        forward, reverse = rows[offset : offset + 2]
        if any(row["Label"] not in ANLI_OPTIONS for row in (forward, reverse)):
            raise ValueError("GLUE diagnostic contains an unknown NLI relation")
        if not all(
            row["Premise"].strip() and row["Hypothesis"].strip() for row in (forward, reverse)
        ):
            raise ValueError("GLUE diagnostic contains empty sentence text")
        if (
            forward["Premise"] != reverse["Hypothesis"]
            or forward["Hypothesis"] != reverse["Premise"]
            or any(forward[field] != reverse[field] for field in (*TAG_FIELDS, "Domain"))
        ):
            raise ValueError("GLUE diagnostic rows must be reverse directions of one tagged pair")
        texts = tuple(sorted((forward["Premise"].strip(), forward["Hypothesis"].strip())))
        if texts in excluded:
            conflicting_duplicates.append(offset // 2)
            continue
        signature = (
            tuple(
                sorted(
                    (row["Premise"], row["Hypothesis"], row["Label"]) for row in (forward, reverse)
                )
            ),
            tuple(forward[field] for field in (*TAG_FIELDS, "Domain")),
        )
        if texts in unique:
            if signature == unique[texts][1]:
                exact_duplicates.append(offset // 2)
            else:
                conflicting_duplicates.extend((unique[texts][0], offset // 2))
                excluded.add(texts)
                del unique[texts]
            continue
        unique[texts] = (offset // 2, signature, (forward, reverse))

    samples = []
    tags_by_group = {}
    for texts, (pair_index, _, pair_rows) in sorted(unique.items(), key=lambda item: item[1][0]):
        group_id = "glue:pair:" + hashlib.sha256(canonical(texts)).hexdigest()
        tags_by_group[group_id] = {
            "domain": pair_rows[0]["Domain"],
            "coarse": {
                field: [tag.strip() for tag in pair_rows[0][field].split(";") if tag.strip()]
                for field in TAG_FIELDS
            },
        }
        for direction, row in enumerate(pair_rows):
            samples.append(
                {
                    "id": f"glue:diagnostic:{pair_index}:{direction}",
                    "group_id": group_id,
                    "task": "anli_nli",
                    "state": {"premise": row["Premise"], "hypothesis": row["Hypothesis"]},
                    "gold": row["Label"],
                    "options": ANLI_OPTIONS,
                }
            )
    audit = {
        "source_rows": len(rows),
        "source_pairs": len(rows) // 2,
        "selected_pairs": len(unique),
        "exact_duplicate_pair_indices": exact_duplicates,
        "conflicting_pair_indices": sorted(set(conflicting_duplicates)),
    }
    return samples, audit, tags_by_group


def prepare_diagnostic(output: Path, source: Path, expected_sha256: str = SOURCE_SHA256) -> dict:
    if output.exists():
        raise ValueError("Diagnostic output directory must be new")
    raw = source.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected_sha256:
        raise ValueError("GLUE diagnostic source hash differs from the frozen protocol")
    samples, audit, tags_by_group = diagnostic_pairs(raw)
    payload = b"".join(canonical(sample) + b"\n" for sample in samples)
    selected_sha256 = hashlib.sha256(payload).hexdigest()
    if digest == SOURCE_SHA256 and (
        selected_sha256 != SELECTED_SHA256 or len(samples) != 1098 or audit["selected_pairs"] != 549
    ):
        raise ValueError("GLUE diagnostic selection differs from the frozen protocol")
    manifest = {
        "schema_version": 1,
        "purpose": "conll_linguistic_diagnostic_confirmation",
        "source_url": SOURCE_URL,
        "source_sha256": digest,
        "subset_sha256": selected_sha256,
        "samples": len(samples),
        "independent_groups": audit["selected_pairs"],
        "audit": audit,
        "tags_by_group": tags_by_group,
        "seed": 2026120203,
    }
    output.mkdir(parents=True)
    output.chmod(0o700)
    (output / "pilot.jsonl").write_bytes(payload)
    (output / "manifest.json").write_bytes(canonical(manifest) + b"\n")
    for path in output.iterdir():
        path.chmod(0o600)
    return manifest


def load_diagnostic(directory: Path) -> tuple[list[dict], dict]:
    samples, manifest = load(directory)
    if manifest.get("purpose") != "conll_linguistic_diagnostic_confirmation":
        raise ValueError("GLUE diagnostic requires its own frozen dataset purpose")
    groups = {}
    for sample in samples:
        groups.setdefault(sample["group_id"], []).append(sample)
    if len(groups) != manifest["independent_groups"] or any(
        len(group) != 2 for group in groups.values()
    ):
        raise ValueError("GLUE diagnostic requires complete bidirectional source pairs")
    for group in groups.values():
        first, second = group
        if (
            first["state"]["premise"] != second["state"]["hypothesis"]
            or first["state"]["hypothesis"] != second["state"]["premise"]
        ):
            raise ValueError("GLUE diagnostic reverse-direction texts do not match")
    if set(manifest.get("tags_by_group", {})) != set(groups):
        raise ValueError("GLUE diagnostic tags do not cover exactly the selected pairs")
    return samples, manifest
