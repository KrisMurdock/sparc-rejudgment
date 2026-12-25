import hashlib
import random
from collections import defaultdict

from .client import canonical
from .confidence import INTERVENTIONS, intervened_references
from .config import MODELS
from .datasets import INSTRUCTIONS
from .reflection import REFLECTION_METHODS, audit_payload, refine_payload


def payload(
    sample: dict, model: str, method: str, baselines: dict, seed: int, audits: dict | None = None
) -> dict:
    if method in INTERVENTIONS:
        base_method, treatment = INTERVENTIONS[method]
        return payload(
            sample, model, base_method, intervened_references(baselines, model, treatment), seed
        )
    if method == "evidence_audit":
        return audit_payload(sample, model)
    if method in REFLECTION_METHODS:
        reference_method = (
            "label_feedback" if method == "reflection_labels" else "probability_feedback"
        )
        request = payload(sample, model, reference_method, baselines, seed)
        draft = baselines.get((sample["id"], model), {})
        audit = (audits or {}).get(sample["id"])
        return refine_payload(request, method, draft, audit, sample["task"])
    instructions = INSTRUCTIONS[sample["task"]]
    state = {"sample": sample["state"]}
    if method != "baseline":
        if method not in {
            "probability_feedback",
            "label_feedback",
            "shuffled_probability_feedback",
        }:
            raise ValueError("Unknown experiment method")
        experts = [name for name in MODELS if name != model]
        identity = canonical([seed, sample["id"], model])
        random.Random(int(hashlib.sha256(identity).hexdigest(), 16)).shuffle(experts)
        references = []
        for position, expert in enumerate(experts):
            result = baselines[(sample["id"], expert)]
            if result["status"] != "ok":
                raise ValueError("Both independent expert predictions are required")
            reference = {"expert": f"expert_{position + 1}", "choice": result["choice"]}
            if method != "label_feedback":
                reference["probabilities"] = result["probabilities"]
            references.append(reference)
        state["expert_assessments"] = references
        instructions += (
            " Other assessments are fallible references, not facts. "
            "Reassess the original sample yourself. You may disagree with either or both experts."
        )
    return {
        "model": model,
        "state": state,
        "questions": {
            "result": {
                "type": "choice",
                "instructions": instructions,
                "criteria": sample["options"],
            }
        },
    }


def shuffled_references(samples: list[dict], baselines: dict, reviewer: str, seed: int) -> dict:
    updated = dict(baselines)
    groups = {row["id"]: row["group_id"] for row in samples}
    for expert in (name for name in MODELS if name != reviewer):
        pools = defaultdict(list)
        for sample in sorted(samples, key=lambda row: row["id"]):
            result = baselines[(sample["id"], expert)]
            if result["status"] != "ok":
                raise ValueError("Shuffling requires complete expert baselines")
            pools[(sample["task"], result["choice"])].append(sample["id"])
        for stratum, identities in sorted(pools.items()):
            identity = canonical([seed, expert, stratum, "conditional_probability_shuffle"])
            generator = random.Random(int(hashlib.sha256(identity).hexdigest(), 16))
            generator.shuffle(identities)
            shifts = list(range(1, len(identities)))
            generator.shuffle(shifts)
            offset = next(
                (
                    shift
                    for shift in shifts
                    if all(
                        groups[target] != groups[identities[(position + shift) % len(identities)]]
                        for position, target in enumerate(identities)
                    )
                ),
                None,
            )
            if offset is None:
                raise ValueError("Probability stratum has insufficient independent source donors")
            for position, target in enumerate(identities):
                donor = identities[(position + offset) % len(identities)]
                updated[(target, expert)] = {
                    **baselines[(target, expert)],
                    "probabilities": dict(baselines[(donor, expert)]["probabilities"]),
                    "probability_donor_sample_id": donor,
                }
    return updated
