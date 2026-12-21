"""Democratic Forest Intelligence (dfi).

Universal, ecologically constrained, and democratically governed AI toolkit
for forest restoration.
"""

from dfi.config import (
    COMPUTE_REGIONS,
    WORLDCOVER_CLASSES,
    StudyAreaConfig,
    list_presets,
    load_preset,
)

__version__ = "0.2.0"

__all__ = [
    "COMPUTE_REGIONS",
    "WORLDCOVER_CLASSES",
    "StudyAreaConfig",
    "__version__",
    "list_presets",
    "load_preset",
]
