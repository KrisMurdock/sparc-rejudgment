import hashlib
import io
import json
import random
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from .client import canonical
from .datasets import ANLI_OPTIONS, load, trec_samples

ANLI_URL = "https://dl.fbaipublicfiles.com/anli/anli_v1.0.zip"
VERIFIERS_URL = (
    "https://raw.githubusercontent.com/facebookresearch/anli/main/"
    "verifier_labels/verifier_labels_R1-3.jsonl"
)
TREC_MIRROR = "https://raw.githubusercontent.com/thtrieu/qclass_dl/master/data/train"
ANLI_MEMBER = "anli_v1.0/R3/dev.jsonl"
LABELS = {"e": "entailment", "n": "neutral", "c": "contradiction"}


def text_fingerprint(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).casefold().encode()).hexdigest()


def archive_rows(raw: bytes, split: str = "dev") -> list[dict]:
    if split not in {"dev", "test"}:
        raise ValueError("ANLI supports only explicit R3 dev or test splits")
    if len(raw) > 25_000_000:
        raise ValueError("ANLI archive exceeds the bounded download size")
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            member = archive.getinfo(f"anli_v1.0/R3/{split}.jsonl")
            if member.file_size > 15_000_000:
                raise ValueError("ANLI split exceeds the bounded uncompressed size")
            return [json.loads(line) for line in archive.read(member).splitlines()]
    except (zipfile.BadZipFile, KeyError) as error:
        raise ValueError("ANLI archive requires the official R3 development member") from error


def anli_samples(
    raw: bytes,
    verifier_raw: bytes,
    per_class: int,
    seed: int,
    excluded_groups: set[str] | None = None,
    *,
    split: str = "dev",
) -> list[dict]:
    if per_class < 1:
        raise ValueError("ANLI requires a positive per-class sample count")
    verifier_rows = [json.loads(line) for line in verifier_raw.splitlines()]
    verifiers = {row["uid"]: row["verifier labels"] for row in verifier_rows}
    if len(verifiers) != len(verifier_rows):
        raise ValueError("ANLI verifier labels have duplicate identities")
    rows = archive_rows(raw, split)
    identities = set()
    groups = set(excluded_groups or ())
    pools = defaultdict(list)
    for row in sorted(rows, key=lambda value: value["uid"]):
        if row["uid"] in identities:
            raise ValueError("ANLI split has duplicate identities")
        identities.add(row["uid"])
        if row["label"] not in LABELS or not all(
            isinstance(row.get(field), str) and row[field].strip()
            for field in ("uid", "context", "hypothesis")
        ):
            raise ValueError("ANLI row violates the dataset contract")
        labels = verifiers.get(row["uid"], [])
        if len(labels) not in {2, 3} or any(label not in LABELS for label in labels):
            raise ValueError("ANLI development rows require released verifier labels")
        if labels.count(row["label"]) < 2:
            raise ValueError("ANLI reference label lacks two matching human verifiers")
        group = "anli:premise:" + text_fingerprint(row["context"])
        if group in groups:
            continue
        groups.add(group)
        pools[row["label"]].append(
            {
                "id": "anli:r3:" + row["uid"],
                "group_id": group,
                "task": "anli_nli",
                "state": {"premise": row["context"], "hypothesis": row["hypothesis"]},
                "gold": LABELS[row["label"]],
                "options": ANLI_OPTIONS,
            }
        )
    generator = random.Random(seed)
    selected = []
    for label in sorted(LABELS):
        generator.shuffle(pools[label])
        if len(pools[label]) < per_class:
            raise ValueError("ANLI has insufficient independent source premises")
        selected.extend(pools[label][:per_class])
    return selected


def prepare_cross_task(
    directory: Path,
    archive_file: Path,
    verifier_file: Path,
    trec_file: Path,
    excluded_directories: tuple[Path, ...],
    anli_per_class: int,
    trec_per_class: int,
    seed: int,
    trec_url: str = TREC_MIRROR,
    *,
    split: str = "dev",
    purpose: str = "cross_task_mechanism_exploration",
) -> dict:
    if directory.exists():
        raise ValueError("Cross-task directory already exists; do not overwrite frozen samples")
    if not excluded_directories or trec_per_class < 1:
        raise ValueError(
            "Cross-task sampling requires observed-data exclusions and positive counts"
        )
    excluded_questions, excluded_groups, exclusions = set(), set(), []
    for excluded_directory in excluded_directories:
        observed, manifest = load(excluded_directory)
        exclusions.append(manifest["subset_sha256"])
        for row in observed:
            if row["task"] == "trec_coarse":
                excluded_questions.add(text_fingerprint(row["state"]["question"]))
            if row["task"] == "anli_nli":
                excluded_groups.add("anli:premise:" + text_fingerprint(row["state"]["premise"]))
    archive_raw, verifier_raw, trec_raw = (
        path.read_bytes() for path in (archive_file, verifier_file, trec_file)
    )
    selected = anli_samples(
        archive_raw, verifier_raw, anli_per_class, seed, excluded_groups, split=split
    )
    available_lines = [
        line
        for line in trec_raw.decode("latin-1").splitlines()
        if text_fingerprint(line.partition(" ")[2]) not in excluded_questions
    ]
    trec = trec_samples("\n".join(available_lines).encode("latin-1"), trec_per_class, seed)
    for row in trec:
        row["id"] = "trec:question:" + text_fingerprint(row["state"]["question"])
        row["group_id"] = row["id"]
    selected.extend(trec)
    if len({row["group_id"] for row in selected}) != len(selected):
        raise ValueError("Cross-task samples must have independent source texts")
    random.Random(seed).shuffle(selected)
    raw = b"".join(canonical(row) + b"\n" for row in selected)
    manifest = {
        "schema_version": 1,
        "purpose": purpose,
        "seed": seed,
        "samples": len(selected),
        "independent_groups": len(selected),
        "subset_sha256": hashlib.sha256(raw).hexdigest(),
        "excluded_subsets": exclusions,
        "task_counts": dict(Counter(row["task"] for row in selected)),
        "sources": [
            {
                "dataset": "ANLI",
                "split": f"R3/{split}",
                "url": ANLI_URL,
                "sha256": hashlib.sha256(archive_raw).hexdigest(),
                "member": f"anli_v1.0/R3/{split}.jsonl",
                "source_rows": len(archive_rows(archive_raw, split)),
                "label_origin": "human_adversarial_verified",
            },
            {
                "dataset": "ANLI released verifier labels",
                "url": VERIFIERS_URL,
                "sha256": hashlib.sha256(verifier_raw).hexdigest(),
                "source_rows": len(verifier_raw.splitlines()),
            },
            {
                "dataset": "TREC",
                "split": "train_pool",
                "url": trec_url,
                "sha256": hashlib.sha256(trec_raw).hexdigest(),
                "source_rows": len(trec_raw.splitlines()),
                "label_origin": "inherited_dataset_labels",
            },
        ],
        "caveats": [
            "Fresh development samples, not a powered independent confirmation.",
            "Released human verification is not this project's independent blind annotation.",
            "Known public benchmarks may occur in opaque model training data.",
        ],
    }
    directory.mkdir(parents=True)
    (directory / "pilot.jsonl").write_bytes(raw)
    (directory / "manifest.json").write_bytes(canonical(manifest) + b"\n")
    return manifest
