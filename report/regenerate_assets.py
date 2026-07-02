"""Sunum raporu icin tum PNG ve JSON ciktilarini yeniden uret."""

from __future__ import annotations

import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

ENV = {**os.environ, "PYTHONUTF8": "1", "MPLBACKEND": "Agg", "PYTHONUNBUFFERED": "1"}


def run(cmd: str) -> None:
    print(f"\n>> {cmd}")
    subprocess.run(cmd, shell=True, env=ENV, check=True)


def main() -> None:
    os.makedirs("results/plots", exist_ok=True)
    run("py -3 -m experiments.fitness_documentation")
    run("py -3 -m experiments.run_algorithm_comparison")
    run("py -3 -m experiments.run_single_item_comparison")
    run("py -3 -m experiments.run_ga_convergence")
    run("py -3 -m experiments.plot_ga_parameters")
    try:
        run("py -3 ml/run_model_comparison.py")
    except subprocess.CalledProcessError:
        print("ML grafikleri atlandi (bagimlilik eksik olabilir).")
    run("py -3 -m experiments.run_presentation_results")
    run("py -3 report/prepare_overleaf.py")
    print("\nTamamlandi: report/figures/ + results/presentation_report.json")


if __name__ == "__main__":
    main()
