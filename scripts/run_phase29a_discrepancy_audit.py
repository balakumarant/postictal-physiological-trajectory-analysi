"""CLI runner for Phase 29A — Independent Read-Only Discrepancy Audit."""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.discrepancy_audit import run_phase29a_discrepancy_audit


def main() -> None:
    res = run_phase29a_discrepancy_audit(ROOT)
    print(
        f"PHASE29A_DISCREPANCY_AUDIT_COMPLETE "
        f"protected_verified={res['protected_files_verified']} "
        f"methodology_violation={res['methodology_violation']} "
        f"sleep_hits={res['sleep_hits']}"
    )


if __name__ == "__main__":
    main()
