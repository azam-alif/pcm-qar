"""Public engine API shared by the CLI and the desktop app.

Thin re-exports of the calibration, sorting, and restoration entry points.
The scientific implementations live in calibrate.py, sorting.py, and
environment.py; this module only gathers them in one place.
"""

from __future__ import annotations

from pcm_qar.calibrate import (
    CalibrationReport,
    CalibrationResult,
    calibrate_pairs,
    run_calibration,
)
from pcm_qar.environment import (
    ensure_restore_model,
    restore_extra_installed,
    restore_model_present,
    restore_status,
    run_check,
    run_setup,
)
from pcm_qar.errors import PcmQarError
from pcm_qar.sorting import (
    SortError,
    SortEvent,
    SortSummary,
    format_sort_event,
    format_sort_summary,
    run_sort,
    sort_session,
    validate_sort_paths,
)

__all__ = [
    "CalibrationReport",
    "CalibrationResult",
    "PcmQarError",
    "SortError",
    "SortEvent",
    "SortSummary",
    "calibrate_pairs",
    "ensure_restore_model",
    "format_sort_event",
    "format_sort_summary",
    "restore_extra_installed",
    "restore_model_present",
    "restore_status",
    "run_calibration",
    "run_check",
    "run_setup",
    "run_sort",
    "sort_session",
    "validate_sort_paths",
]
