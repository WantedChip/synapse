"""Audit, health check, decay scanning, and background synthesis subsystem for Synapse."""

from synapse.audit.decay import (
    AbandonedBranch,
    ContradictionCandidate,
    DanglingLink,
    DecayReport,
    DecayScanner,
    OrphanNote,
    StaleDraft,
    format_decay_report,
    scan_decay,
)
from synapse.audit.summarizer import (
    SummarizerReport,
    SynthesisDraft,
    UnsummarizedNote,
    VaultSummarizer,
    find_unsummarized_notes,
    generate_synthesis,
    run_summary_task,
)

__all__ = [
    "AbandonedBranch",
    "ContradictionCandidate",
    "DanglingLink",
    "DecayReport",
    "DecayScanner",
    "OrphanNote",
    "StaleDraft",
    "SummarizerReport",
    "SynthesisDraft",
    "UnsummarizedNote",
    "VaultSummarizer",
    "find_unsummarized_notes",
    "format_decay_report",
    "generate_synthesis",
    "run_summary_task",
    "scan_decay",
]
