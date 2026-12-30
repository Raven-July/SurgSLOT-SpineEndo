from __future__ import annotations

from dataclasses import dataclass


DOCTOR_LABELS = frozenset(
    {
        "blood vessel",
        "bone",
        "bubble",
        "disc",
        "dura",
        "fat",
        "lig flavum",
        "retractor",
        "soft tissue",
    }
)

FIXED_YOLO_MAPPING = {
    "Bone": "bone",
    "LF": "lig flavum",
    "SoftTissue": "soft tissue",
    "Vessel": "blood vessel",
    "Dura": "dura",
    "Fat": "fat",
}

IGNORED_YOLO_LABELS = frozenset({"BF", "Care"})


@dataclass(frozen=True)
class MappingDecision:
    source_label: str
    mapped_label: str | None
    status: str


class LabelMapper:
    """Map the private model vocabulary into the doctor's canonical vocabulary."""

    def __init__(self, instrument_label: str = "retractor") -> None:
        if instrument_label != "ignore" and instrument_label not in DOCTOR_LABELS:
            choices = ", ".join(sorted(DOCTOR_LABELS))
            raise ValueError(
                f"Instrument target must be 'ignore' or a doctor label: {choices}"
            )
        self.instrument_label = instrument_label

    def map(self, source_label: str) -> MappingDecision:
        if source_label in IGNORED_YOLO_LABELS:
            return MappingDecision(source_label, None, "ignored")
        if source_label == "Instrument":
            if self.instrument_label == "ignore":
                return MappingDecision(source_label, None, "ignored_by_configuration")
            return MappingDecision(source_label, self.instrument_label, "mapped")
        mapped = FIXED_YOLO_MAPPING.get(source_label)
        if mapped is None:
            return MappingDecision(source_label, None, "unknown_source_label")
        return MappingDecision(source_label, mapped, "mapped")

    def report(self) -> dict[str, str | None]:
        result: dict[str, str | None] = dict(FIXED_YOLO_MAPPING)
        result["Instrument"] = (
            None if self.instrument_label == "ignore" else self.instrument_label
        )
        result.update({label: None for label in sorted(IGNORED_YOLO_LABELS)})
        return result
