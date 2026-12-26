"""Label sets from the SecureQwen paper (Tables 8, 12, 14)."""
from __future__ import annotations

UNK = "UNK"

# Paper Table 8 (function-level, 14 CWEs + SAFE; SAFE last).
FUNCTION_LEVEL_LABELS = [
    "CWE-20", "CWE-22", "CWE-259", "CWE-295", "CWE-319",
    "CWE-327", "CWE-330", "CWE-377", "CWE-400", "CWE-502",
    "CWE-605", "CWE-703", "CWE-78", "CWE-89", "SAFE",
]

# Paper Table 12 (source-code-level, 12 CWEs + SAFE).
SOURCE_LEVEL_LABELS = [
    "CWE-22", "CWE-259", "CWE-319", "CWE-327", "CWE-328",
    "CWE-377", "CWE-502", "CWE-605", "CWE-611", "CWE-77",
    "CWE-78", "CWE-89", "SAFE",
]

# Paper Table 14 / VUDENC dataset (7 vulnerability types).
VUDENC_TYPES = [
    "SQLInjection", "XSS", "CommandInjection", "XSRF",
    "RemoteCodeExecution", "PathDisclosure", "OpenRedirect",
]

LABEL_SETS = {
    "function_level": FUNCTION_LEVEL_LABELS,
    "source_code_level": SOURCE_LEVEL_LABELS,
    "vudenc": VUDENC_TYPES,
}


def label2id(label_set: str = "function_level") -> dict[str, int]:
    """Deterministic label -> index mapping for a label set."""
    labels = LABEL_SETS[label_set]
    return {lab: i for i, lab in enumerate(labels)}
