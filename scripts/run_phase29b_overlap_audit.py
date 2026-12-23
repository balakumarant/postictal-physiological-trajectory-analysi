"""CLI runner for Phase 29B — Focused Read-Only Overlap Audit."""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.phase29b_overlap_audit import run_phase29b_overlap_audit


def main() -> None:
    res = run_phase29b_overlap_audit(ROOT)
    print(
        f"PHASE29B_OVERLAP_AUDIT_COMPLETE "
        f"osf_rows={len(res['osf_rows'])} "
        f"shobana_rows={len(res['shobana_rows'])} "
        f"three_way={len(res['three_way_rows'])} "
        f"reassess={len(res['reassess_rows'])} "
        f"protected_verified={len(res['protected_hashes'])} "
        f"recs={res['rec_counts']}"
    )


if __name__ == "__main__":
    main()
