"""CLI runner for Phase 29B — Literature Alignment and Research Novelty Assessment."""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.literature_alignment import run_phase29b_literature_assessment


def main() -> None:
    res = run_phase29b_literature_assessment(ROOT)
    print(
        f"PHASE29B_LITERATURE_COMPLETE "
        f"refs={len(res['inventory_rows'])} "
        f"seizeit2_audit={len(res['seizeit2_rows'])} "
        f"novelty={len(res['novelty_rows'])} "
        f"gaps={len(res['gap_rows'])} "
        f"protected_verified={res['protected_files_verified']}"
    )


if __name__ == "__main__":
    main()
