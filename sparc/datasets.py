import hashlib
import http.client
import json
import random
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

from .client import canonical

TREC_URL = "https://cogcomp.seas.upenn.edu/Data/QA/QC/train_5500.label"
HALU_URL = "https://raw.githubusercontent.com/RUCAIBox/HaluEval/main/data/qa_data.json"
TREC_OPTIONS = {
    "ABBR": "An abbreviation or its expanded form.",
    "DESC": "A definition, explanation, reason or manner of doing something.",
    "ENTY": "An entity, object, substance or other thing, excluding people and locations.",
    "HUM": "A person, group of people, title or description of a person.",
    "LOC": "A location, such as a city, country or geographic feature.",
    "NUM": "A numeric answer, such as a count, date, duration, amount or measurement.",
}
HALU_OPTIONS = {
    "supported": "The answer's factual claims are supported by the supplied knowledge.",
    "unsupported": "The answer contradicts the knowledge or makes unsupported factual claims.",
}
ANLI_OPTIONS = {
    "entailment": "The premise establishes that the hypothesis is true.",
    "neutral": "The premise establishes neither the hypothesis nor its negation.",
    "contradiction": "The hypothesis conflicts with what the premise establishes.",
}
INSTRUCTIONS = {
    "trec_coarse": "Classify the question by the type of information its answer asks for.",
    "halu_grounded": (
        "Decide whether the answer is factually supported by the supplied knowledge. "
        "Use only the supplied evidence, not general knowledge."
    ),
    "anli_nli": (
        "Classify the relation of the hypothesis to the premise. Use only the supplied premise. "
        "Choose entailment if the hypothesis follows, contradiction if it conflicts, and neutral "
        "if neither its truth nor its negation is established. Do not assume missing facts."
    ),
}


def download(url: str, target: Path, max_bytes: int = 15_000_000) -> bytes:
    if (
        isinstance(max_bytes, bool)
        or not isinstance(max_bytes, int)
        or not 0 < max_bytes <= 25_000_000
    ):
        raise ValueError("Dataset download limit must be between 1 and 25000000 bytes")
    if target.is_file():
        raw = target.read_bytes()
        if len(raw) > max_bytes:
            raise ValueError("Cached dataset exceeds the download limit")
        return raw
    request = urllib.request.Request(url, headers={"User-Agent": "sparc/0.1"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                raw = response.read(max_bytes + 1)
                declared = response.headers.get("Content-Length")
                if declared and int(declared) != len(raw):
                    raise ValueError("Dataset download length does not match the response")
            break
        except urllib.error.HTTPError as error:
            status = error.code
            error.close()
            if status not in {408, 429, 500, 502, 503, 504}:
                raise ValueError("Dataset source returned a non-retryable HTTP error") from None
        except (urllib.error.URLError, TimeoutError, OSError, http.client.IncompleteRead):
            pass
        if attempt == 2:
            raise ValueError("Dataset download failed after three bounded attempts")
        time.sleep(0.5 * (attempt + 1))
    if len(raw) > max_bytes:
        raise ValueError("Dataset exceeds the download limit")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_bytes(raw)
    temporary.replace(target)
    return raw


def trec_samples(raw: bytes, per_class: int, seed: int) -> list[dict]:
    pools = defaultdict(list)
    for position, line in enumerate(raw.decode("latin-1").splitlines()):
        label, separator, text = line.partition(" ")
        coarse = label.split(":")[0]
        if not separator or coarse not in TREC_OPTIONS:
            raise ValueError("Invalid TREC source row")
        pools[coarse].append((position, text))
    generator = random.Random(seed)
    samples = []
    for label in TREC_OPTIONS:
        if len(pools[label]) < per_class:
            raise ValueError("TREC class has insufficient samples")
        for position, text in generator.sample(pools[label], per_class):
            identity = f"trec:train:{position}"
            samples.append(
                {
                    "id": identity,
                    "group_id": identity,
                    "task": "trec_coarse",
                    "state": {"question": text},
                    "options": TREC_OPTIONS,
                    "gold": label,
                }
            )
    return samples


def halu_rows(raw: bytes) -> list[dict]:
    text = raw.decode("utf-8")
    try:
        decoded = json.loads(text)
        rows = decoded if isinstance(decoded, list) else [decoded]
    except json.JSONDecodeError:
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    return rows


def halu_samples(
    raw: bytes, source_count: int, seed: int, positions: list[int] | None = None
) -> list[dict]:
    rows = halu_rows(raw)
    if not 1 <= source_count <= len(rows):
        raise ValueError("Invalid HaluEval sample count")
    if positions is None:
        positions = random.Random(seed).sample(range(len(rows)), source_count)
    if len(set(positions)) != source_count or any(
        not 0 <= position < len(rows) for position in positions
    ):
        raise ValueError("Invalid HaluEval source positions")
    samples = []
    for position in positions:
        row = rows[position]
        identity = f"halu:qa:{position}"
        for field, gold in [("right_answer", "supported"), ("hallucinated_answer", "unsupported")]:
            state = {
                "knowledge": row["knowledge"],
                "question": row["question"],
                "answer": row[field],
            }
            if any(not isinstance(value, str) or not value.strip() for value in state.values()):
                raise ValueError("HaluEval contains an invalid source row")
            samples.append(
                {
                    "id": identity + ":" + gold,
                    "group_id": identity,
                    "task": "halu_grounded",
                    "state": state,
                    "options": HALU_OPTIONS,
                    "gold": gold,
                }
            )
    return samples


def prepare(
    directory: Path, per_class: int, halu_sources: int, seed: int, trec_url: str = TREC_URL
) -> dict:
    if per_class < 1 or halu_sources < 1:
        raise ValueError("Both datasets require positive sample counts")
    trec_identity = hashlib.sha256(trec_url.encode()).hexdigest()
    raw_trec = download(trec_url, directory / "raw" / f"trec_{trec_identity}.label")
    raw_halu = download(HALU_URL, directory / "raw" / "halu_qa.jsonl")
    samples = trec_samples(raw_trec, per_class, seed) + halu_samples(raw_halu, halu_sources, seed)
    random.Random(seed).shuffle(samples)
    data = b"".join(canonical(sample) + b"\n" for sample in samples)
    manifest = {
        "schema_version": 1,
        "seed": seed,
        "purpose": "exploratory_development_pilot",
        "samples": len(samples),
        "independent_groups": len({row["group_id"] for row in samples}),
        "trec_per_class": per_class,
        "halu_source_questions": halu_sources,
        "subset_sha256": hashlib.sha256(data).hexdigest(),
        "sources": [
            {
                "dataset": "TREC",
                "split": "train",
                "url": trec_url,
                "canonical_url": TREC_URL,
                "sha256": hashlib.sha256(raw_trec).hexdigest(),
                "source_rows": len(raw_trec.decode("latin-1").splitlines()),
            },
            {
                "dataset": "HaluEval QA",
                "split": "public_qa_pool",
                "url": HALU_URL,
                "sha256": hashlib.sha256(raw_halu).hexdigest(),
                "source_rows": len(raw_halu.decode("utf-8").splitlines()),
                "label_origin": "synthetic_negatives",
            },
        ],
        "caveats": [
            "Pilot samples are development data, not a frozen confirmatory test set.",
            "HaluEval answers from one question are clustered, not independent samples.",
            "HaluEval correctness labels are inherited, not newly human-adjudicated.",
            "Respect upstream dataset licenses before redistributing any source text.",
        ],
    }
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "pilot.jsonl").write_bytes(data)
    (directory / "manifest.json").write_bytes(canonical(manifest) + b"\n")
    return manifest


def source_fingerprint(state: dict) -> str:
    return hashlib.sha256(canonical([state["knowledge"], state["question"]])).hexdigest()


def prepare_confirmation(
    directory: Path,
    raw_file: Path,
    excluded_directory: Path,
    source_count: int,
    seed: int,
    extra_excluded: tuple[Path, ...] = (),
    purpose: str = "independent_confirmation",
) -> dict:
    if directory.exists():
        raise ValueError("Confirmation directory already exists; do not overwrite frozen samples")
    if source_count < 2:
        raise ValueError("Confirmation requires at least two source questions")
    pilot, pilot_manifest = load(excluded_directory)
    raw = raw_file.read_bytes()
    source = next(row for row in pilot_manifest["sources"] if row["dataset"] == "HaluEval QA")
    digest = hashlib.sha256(raw).hexdigest()
    if digest != source["sha256"]:
        raise ValueError("Confirmation source does not match the pilot source hash")
    excluded = {row["group_id"] for row in pilot if row["task"] == "halu_grounded"}
    fingerprints = {
        source_fingerprint(row["state"]) for row in pilot if row["task"] == "halu_grounded"
    }
    excluded_hashes = [pilot_manifest["subset_sha256"]]
    for prior_directory in extra_excluded:
        previous, previous_manifest = load(prior_directory)
        previous_source = next(
            row for row in previous_manifest["sources"] if row["dataset"] == "HaluEval QA"
        )
        if previous_source["sha256"] != digest:
            raise ValueError("Previous source pool has a different source-file hash")
        excluded.update(row["group_id"] for row in previous if row["task"] == "halu_grounded")
        fingerprints.update(
            source_fingerprint(row["state"]) for row in previous if row["task"] == "halu_grounded"
        )
        excluded_hashes.append(previous_manifest["subset_sha256"])
    rows = halu_rows(raw)
    candidates = list(range(len(rows)))
    random.Random(seed).shuffle(candidates)
    positions = []
    for position in candidates:
        fingerprint = source_fingerprint(rows[position])
        if f"halu:qa:{position}" in excluded or fingerprint in fingerprints:
            continue
        positions.append(position)
        fingerprints.add(fingerprint)
        if len(positions) == source_count:
            break
    if len(positions) != source_count:
        raise ValueError("Insufficient non-overlapping HaluEval source questions")
    samples = halu_samples(raw, source_count, seed, positions)
    random.Random(seed).shuffle(samples)
    data = b"".join(canonical(sample) + b"\n" for sample in samples)
    manifest = {
        "schema_version": 1,
        "purpose": purpose,
        "seed": seed,
        "samples": len(samples),
        "independent_groups": source_count,
        "halu_source_questions": source_count,
        "subset_sha256": hashlib.sha256(data).hexdigest(),
        "excluded_subset_sha256": pilot_manifest["subset_sha256"],
        "excluded_groups": sorted(excluded),
        "content_deduplication": "knowledge_and_question_sha256",
        "sources": [{**source, "split": "held_out_after_pilot", "source_rows": len(rows)}],
        "caveats": [
            "Frozen candidate chosen using a separate development pilot.",
            "One source contributes two correlated answers; preserve source pairs.",
            "Labels are inherited and have not been independently audited.",
            "Held-out from this pilot does not imply absent from model pretraining.",
        ],
    }
    if extra_excluded:
        manifest["excluded_subsets_sha256"] = excluded_hashes
    directory.mkdir(parents=True)
    (directory / "pilot.jsonl").write_bytes(data)
    (directory / "manifest.json").write_bytes(canonical(manifest) + b"\n")
    return manifest


def prepare_reflection_development(
    directory: Path, pilot_directory: Path, purpose: str = "reflection_development"
) -> dict:
    if purpose not in {"reflection_development", "confidence_mechanism_exploration"}:
        raise ValueError("Observed samples cannot be relabeled as held-out confirmation data")
    if directory.exists():
        raise ValueError("Reflection development directory already exists")
    pilot, original = load(pilot_directory)
    samples = [row for row in pilot if row["task"] == "halu_grounded"]
    if not samples:
        raise ValueError("Development pilot has no HaluEval samples")
    raw = b"".join(canonical(row) + b"\n" for row in samples)
    manifest = {
        "schema_version": 1,
        "purpose": purpose,
        "seed": original["seed"],
        "samples": len(samples),
        "independent_groups": len({row["group_id"] for row in samples}),
        "subset_sha256": hashlib.sha256(raw).hexdigest(),
        "parent_subset_sha256": original["subset_sha256"],
        "sources": [row for row in original["sources"] if row["dataset"] == "HaluEval QA"],
        "caveats": ["Previously observed pilot samples are development data, not a new test."],
    }
    directory.mkdir(parents=True)
    (directory / "pilot.jsonl").write_bytes(raw)
    (directory / "manifest.json").write_bytes(canonical(manifest) + b"\n")
    return manifest


def load(directory: Path) -> tuple[list[dict], dict]:
    raw = (directory / "pilot.jsonl").read_bytes()
    manifest = json.loads((directory / "manifest.json").read_bytes())
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported dataset schema")
    if hashlib.sha256(raw).hexdigest() != manifest["subset_sha256"]:
        raise ValueError("Dataset content does not match its manifest")
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if len(rows) != manifest["samples"] or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Dataset count or identities are invalid")
    for row in rows:
        if row["task"] not in INSTRUCTIONS or row["gold"] not in row["options"]:
            raise ValueError("Invalid dataset task or label")
    return rows, manifest
