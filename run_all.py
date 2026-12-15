"""
Run ALL experiments in one go and collect every graph into one folder.

It simply calls each study script in turn (same Python, same --data_dir),
then copies all the result PNGs into ./all_results/ so you have everything
in one place for your report.

    python run_all.py --data_dir ./data

Options:
    --only fedua rounds        # run just some studies (names below)
    --quick                    # fast smoke run (tiny settings) to test wiring

Study names: variants, fedua, rounds, scalability, compute
Full run takes roughly 30-45 min on CPU; --quick takes a couple of minutes.
"""

import argparse
import glob
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable

# name -> (script, full-run args, quick args, output folder)
STUDIES = {
    "variants": ("fedavg_variants.py",
                 ["--rounds", "25", "--local_epochs", "3"],
                 ["--rounds", "3", "--local_epochs", "1"],
                 "output_variants"),
    "fedua": ("fedua_paper.py",
              ["--partition", "service", "--rounds", "25", "--local_epochs", "3"],
              ["--partition", "service", "--rounds", "3", "--local_epochs", "1"],
              "output_fedua"),
    "rounds": ("rounds_study.py",
               ["--rounds_list", "15", "25", "50", "--local_epochs", "3"],
               ["--rounds_list", "2", "3", "--local_epochs", "1"],
               "output_rounds"),
    "scalability": ("scalability_study.py",
                    ["--clients_list", "2", "5", "10", "20", "50", "--rounds", "20"],
                    ["--clients_list", "2", "5", "--rounds", "2"],
                    "output_scalability"),
    "compute": ("compute_tier_study.py",
                ["--compute_tiers", "5", "5", "3", "1", "1", "--rounds", "25"],
                ["--compute_tiers", "5", "5", "3", "1", "1", "--rounds", "2"],
                "output_compute"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--only", nargs="+", default=None,
                    help="subset of: " + ", ".join(STUDIES))
    ap.add_argument("--quick", action="store_true", help="tiny settings, just to test it runs")
    args = ap.parse_args()

    chosen = args.only or list(STUDIES.keys())
    for n in chosen:
        if n not in STUDIES:
            raise SystemExit(f"Unknown study '{n}'. Choices: {list(STUDIES)}")

    results_dir = os.path.join(HERE, "all_results")
    os.makedirs(results_dir, exist_ok=True)

    print(f"Running {len(chosen)} studies: {', '.join(chosen)}"
          f"{'  (QUICK test mode)' if args.quick else ''}\n")

    summary = []
    for name in chosen:
        script, full_args, quick_args, out_folder = STUDIES[name]
        extra = quick_args if args.quick else full_args
        cmd = [PY, os.path.join(HERE, script), "--data_dir", args.data_dir] + extra
        print("=" * 70)
        print(f">>> {name}: {script} {' '.join(extra)}")
        print("=" * 70)
        t0 = time.time()
        env = dict(os.environ, TF_CPP_MIN_LOG_LEVEL="2")
        rc = subprocess.run(cmd, env=env).returncode
        dt = time.time() - t0
        ok = rc == 0
        summary.append((name, ok, dt))
        print(f"\n--- {name} {'OK' if ok else 'FAILED (rc=%d)' % rc} in {dt:.0f}s ---\n")

    # gather all PNGs into one folder
    print("=" * 70)
    print("Collecting graphs into all_results/ ...")
    collected = []
    for name in chosen:
        out_folder = STUDIES[name][3]
        for png in glob.glob(os.path.join(HERE, out_folder, "*.png")):
            dest = os.path.join(results_dir, f"{name}__{os.path.basename(png)}")
            shutil.copy(png, dest)
            collected.append(os.path.basename(dest))

    print("\nSUMMARY")
    for name, ok, dt in summary:
        print(f"  {name:>12}: {'OK ' if ok else 'FAIL'}  ({dt:.0f}s)")
    print(f"\n{len(collected)} graphs in {results_dir}:")
    for c in sorted(collected):
        print(f"  - {c}")


if __name__ == "__main__":
    main()
