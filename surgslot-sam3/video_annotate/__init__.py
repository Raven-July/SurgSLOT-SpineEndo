"""Doctor-first YOLO + SurgSLOT-SAM3 video annotation pipeline."""

from .labels import DOCTOR_LABELS, LabelMapper

__all__ = ["DOCTOR_LABELS", "LabelMapper"]
