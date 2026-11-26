"""Orchestrateur : lance les phases dans le bon ordre.

Profils :
  - smoke : 1 categorie, petit coreset, peu d'images -> verification du code ;
  - full  : toutes les categories, tous les decalages, 3 graines -> resultats.

Exemple :
    python scripts/run_all.py --profile smoke
    python scripts/run_all.py --profile full --skip-existing
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str], skip_existing: Path | None = None) -> None:
    if skip_existing is not None and skip_existing.exists():
        print(f"[skip] {skip_existing.name} existe deja")
        return
    printable = " ".join(str(c) for c in cmd)
    print(f"\n$ {printable}\n")
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", choices=["smoke", "full"], default="smoke")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--only", nargs="+", default=None,
                    help="sous-ensemble : reproduce pilot methods n_sweep corruptions latency coverage report")
    ap.add_argument("--categories", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--coreset", type=float, default=None)
    ap.add_argument("--max-test", type=int, default=None)
    ap.add_argument("--shifts", nargs="+", default=None)
    ap.add_argument("--levels", nargs="+", type=int, default=None)
    ap.add_argument("--corruptions", nargs="+", default=None)
    ap.add_argument("--tag", default=None, help="sous-dossier de resultats (ex. smoke)")
    args = ap.parse_args()

    py = sys.executable
    out_prefix = f"{args.tag}/" if args.tag else ""
    results = ROOT / "results" / (args.tag or "")

    def skip(name: str) -> Path | None:
        return results / name if args.skip_existing else None

    common: list[str] = []
    if args.categories:
        common += ["--categories", *args.categories]
    if args.seeds:
        common += ["--seeds", *map(str, args.seeds)]
    if args.coreset is not None:
        common += ["--coreset", str(args.coreset)]
    if args.max_test is not None:
        common += ["--max-test", str(args.max_test)]
    if args.shifts:
        common += ["--shifts", *args.shifts]
    if args.levels:
        common += ["--levels", *map(str, args.levels)]
    if args.corruptions:
        common += ["--corruptions", *args.corruptions]

    if args.profile == "smoke":
        cats = args.categories or ["bottle"]
        coreset = args.coreset if args.coreset is not None else 0.01
        max_test = args.max_test if args.max_test is not None else 20
        seeds = args.seeds or [0]
        shifts = args.shifts or ["gamma"]
        levels = args.levels or [2, 4]
        corruptions = args.corruptions or ["gaussian_blur"]
        common = ["--categories", *cats, "--coreset", str(coreset),
                  "--max-test", str(max_test), "--seeds", *map(str, seeds),
                  "--shifts", *shifts, "--levels", *map(str, levels),
                  "--corruptions", *corruptions]
    else:
        common = ["--categories", *(args.categories or ["bottle", "carpet", "hazelnut"])]
        common += ["--coreset", str(args.coreset if args.coreset is not None else 0.10)]
        if args.max_test is not None:
            common += ["--max-test", str(args.max_test)]
        common += ["--seeds", *(map(str, args.seeds) if args.seeds else ["0", "1", "2"])]
        common += ["--shifts", *(args.shifts or ["gamma", "brightness", "contrast", "color_temp", "shading"])]
        common += ["--levels", *(map(str, args.levels) if args.levels else ["1", "2", "3", "4"])]
        common += ["--corruptions", *(args.corruptions or ["gaussian_blur", "motion_blur", "gaussian_noise", "jpeg", "perspective", "occlusion", "low_res"])]

    phases = args.only or ["reproduce", "pilot", "methods", "n_sweep", "corruptions", "latency", "coverage", "report"]

    if "reproduce" in phases:
        run([py, "scripts/reproduce.py", *common, "--out", f"{out_prefix}phase1_vanilla.csv"],
            skip("phase1_vanilla.csv"))

    if "pilot" in phases:
        run([py, "scripts/pilot.py", *common, "--out", f"{out_prefix}phase2_pilot.csv"],
            skip("phase2_pilot.csv"))

    if "methods" in phases:
        run([py, "scripts/methods.py", *common, "--out", f"{out_prefix}phase3_methods.csv"],
            skip("phase3_methods.csv"))

    if "n_sweep" in phases:
        run([py, "scripts/n_sweep.py", *common, "--out", f"{out_prefix}n_sweep.csv"],
            skip("n_sweep.csv"))

    if "corruptions" in phases:
        run([py, "scripts/corruptions.py", *common, "--out", f"{out_prefix}corruptions.csv"],
            skip("corruptions.csv"))

    if "latency" in phases:
        run([py, "scripts/latency.py", *common, "--out", f"{out_prefix}latency.csv"],
            skip("latency.csv"))

    if "coverage" in phases:
        trials = ["--trials", "500"] if args.profile == "smoke" else ["--trials", "2000"]
        run([py, "scripts/conformal_coverage.py", *common, *trials,
             "--out", f"{out_prefix}conformal_coverage.csv"],
            skip("conformal_coverage.csv"))

    if "report" in phases:
        run([py, "scripts/export_report.py", "--results-dir", str(results)])


if __name__ == "__main__":
    main()
