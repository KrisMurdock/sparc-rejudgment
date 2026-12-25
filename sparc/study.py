from collections import Counter
from dataclasses import dataclass

from .config import MODELS

REPEATED_METHODS = ("probability_feedback", "reflection_state", "reflection_labels")


@dataclass(frozen=True)
class Study:
    name: str
    reviewers: tuple[str, ...]
    feedback_methods: tuple[str, ...]
    auxiliary_methods: tuple[str, ...] = ()

    @classmethod
    def named(cls, name: str) -> "Study":
        if name == "repeated-pipeline":
            return cls(name, (MODELS[-1],), REPEATED_METHODS)
        if name == "pilot":
            return cls(name, MODELS, ("probability_feedback", "label_feedback"))
        if name == "halu-confirmation":
            return cls(
                name,
                (MODELS[-1],),
                ("probability_feedback", "label_feedback", "shuffled_probability_feedback"),
            )
        if name in {"reflection-development", "reflection-confirmation"}:
            return cls(
                name,
                (MODELS[-1],),
                (
                    "probability_feedback",
                    "reflection_prompt",
                    "reflection_state",
                    "reflection_labels",
                    "audit_reflection",
                ),
                ("evidence_audit",),
            )
        if name == "confidence-mechanism":
            return cls(
                name,
                (MODELS[-1],),
                (
                    "probability_feedback",
                    "reflection_state",
                    "soft_legacy",
                    "sharp_legacy",
                    "soft_state",
                    "sharp_state",
                ),
            )
        if name == "cross-task-confidence":
            return cls(
                name,
                (MODELS[-1],),
                (
                    "probability_feedback",
                    "reflection_prompt",
                    "reflection_state",
                    "label_feedback",
                    "reflection_labels",
                    "soft_legacy",
                    "sharp_legacy",
                    "soft_prompt",
                    "sharp_prompt",
                    "soft_state",
                    "sharp_state",
                ),
            )
        raise ValueError("Unknown study profile")

    def methods_for(self, model: str) -> tuple[str, ...]:
        return ("baseline",) + (self.feedback_methods if model in self.reviewers else ())

    def validate(self, samples: list[dict], manifest: dict) -> None:
        purposes = {
            "repeated-pipeline": "repeated_pipeline_confirmation",
            "cross-task-confidence": "cross_task_mechanism_exploration",
            "confidence-mechanism": "confidence_mechanism_exploration",
            "halu-confirmation": "independent_confirmation",
            "reflection-development": "reflection_development",
            "reflection-confirmation": "reflection_confirmation",
        }
        if manifest.get("purpose") == "proposed_repeated_pipeline_unapproved_no_model_calls":
            raise ValueError("Unapproved candidate data cannot be used for model calls")
        if manifest.get("purpose") in purposes.values() and manifest["purpose"] != purposes.get(
            self.name
        ):
            raise ValueError("Held-out confirmation data require the fixed confirmation profile")
        if self.name not in purposes:
            return
        if manifest.get("purpose") != purposes[self.name]:
            raise ValueError("Confirmation requires a held-out manifest")
        if self.name in {"cross-task-confidence", "repeated-pipeline"}:
            if {row["task"] for row in samples} != {"anli_nli", "trec_coarse"}:
                raise ValueError("Cross-task profile requires ANLI and TREC samples")
            if len({row["group_id"] for row in samples}) != len(samples) or (
                len(samples) != manifest["independent_groups"]
                or len(samples) != manifest["samples"]
            ):
                raise ValueError("Cross-task profile requires unique independent source texts")
            if dict(Counter(row["task"] for row in samples)) != manifest["task_counts"]:
                raise ValueError("Cross-task task counts do not match the manifest")
            if self.name == "repeated-pipeline":
                for task in {row["task"] for row in samples}:
                    selected = [row for row in samples if row["task"] == task]
                    counts = Counter(row["gold"] for row in selected)
                    if set(counts) != set(selected[0]["options"]) or len(set(counts.values())) != 1:
                        raise ValueError("Repeated pipeline requires class-balanced source texts")
            return
        if not samples or any(row["task"] != "halu_grounded" for row in samples):
            raise ValueError("Confirmation requires HaluEval QA samples")
        groups = Counter(row["group_id"] for row in samples)
        if set(groups.values()) != {2} or len(groups) != manifest["independent_groups"]:
            raise ValueError("Confirmation must preserve complete source pairs")

    def public(self, samples: int) -> dict:
        return {
            "name": self.name,
            "reviewers": list(self.reviewers),
            "feedback_methods": list(self.feedback_methods),
            "auxiliary_methods": list(self.auxiliary_methods),
            "feedback_schedule": "seeded_interleaved" if self.name != "pilot" else "sequential",
            "expected_records": samples
            * (
                len(MODELS)
                + len(self.reviewers) * (len(self.feedback_methods) + len(self.auxiliary_methods))
            ),
        }
