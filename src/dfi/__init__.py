"""Democratic Forest Intelligence (dfi).

Universal, ecologically constrained, and democratically governed AI toolkit
for forest restoration.
"""

from dfi.config import (
    COMPUTE_REGIONS,
    WORLDCOVER_CLASSES,
    StudyAreaConfig,
    get_active_study,
    list_presets,
    load_preset,
    resolve_study,
    set_active_study,
)

__version__ = "0.2.0"

__all__ = [
    "COMPUTE_REGIONS",
    "WORLDCOVER_CLASSES",
    "StudyAreaConfig",
    "__version__",
    "get_active_study",
    "list_presets",
    "load_preset",
    "resolve_study",
    "set_active_study",
]
