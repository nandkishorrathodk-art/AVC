"""Historical Milestone 7/8 validation and evidence harness.

Its UnifiedCortex2M-era results do not measure the active GUI-Actor VLA. See
``docs/VALIDATION_MODEL_ALIGNMENT.md`` before using these runners or reports.
"""
__version__ = "0.2.0"

from .contracts import EvidenceProvenance
from .evidence_auditor import (
    AuditReport,
    AuditViolation,
    TrialEvidenceAuditor,
    ViolationSeverity,
)

__all__ = [
    "EvidenceProvenance",
    "AuditReport",
    "AuditViolation",
    "TrialEvidenceAuditor",
    "ViolationSeverity",
]
