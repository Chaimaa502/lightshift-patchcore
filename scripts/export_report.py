"""Genere les tableaux et figures du rapport depuis les CSV de resultats.

Exemple :
    python scripts/export_report.py
    python scripts/export_report.py --results-dir results/smoke
"""

from __future__ import annotations

import argparse
from pathlib import Path

from _common import ROOT

from lightshift.report import export_all


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-dir", default=str(ROOT / "results"))
    ap.add_argument("--alpha", type=float, default=0.05)
    args = ap.parse_args()

    result = export_all(args.results_dir, alpha=args.alpha)
    print(f"\nResultats  : {result['results_dir']}")
    print("Fichiers   :")
    for name in result["exported"]:
        print(f"  - {name}")


if __name__ == "__main__":
    main()
