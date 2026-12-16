"""Compare a benchmark JSON file with the checked-in Radeon 860M run."""

import argparse
import json
import math
from pathlib import Path


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compare(reference, run):
    if not run.get("gpu") or not reference.get("gpu"):
        raise ValueError("GPU comparisons require a GPU run in both reports")
    for name, value in reference["settings"].items():
        if run["settings"][name] != value:
            raise ValueError(f"Nonmatching setting {name}. Run with the reference defaults.")
    print(f"Reference: {reference['gpu']['device']} ({reference['gpu']['backend_type']})")
    print(f"New run:   {run['gpu']['device']} ({run['gpu']['backend_type']})")
    if reference["gpu"]["backend_type"] != run["gpu"]["backend_type"]:
        print("Warning: graphics APIs differ.")
    if reference["packages"] != run["packages"]:
        print("Warning: package versions differ.")
    for key, default in (("kernel", "step"), ("finish", "highs")):
        before, after = reference.get(key, default), run.get(key, default)
        if before != after:
            print(f"Different {key}: {before} vs {after}. Ratios include algorithm changes.")
    cases = {c["scenarios"]: c for c in run["cases"]}
    for original in reference["cases"]:
        count = original["scenarios"]
        if count not in cases:
            raise ValueError(f"Missing the {count}-scenario run")
        case = cases[count]
        truth = original["reference"]
        result = case["reference"]
        if result["choice"] != truth["choice"] or not math.isclose(
            result["objective"], truth["objective"], abs_tol=1e-6, rel_tol=0
        ):
            raise ValueError(f"Reference solution changed for {count} scenarios")
        print(f"\n{count} scenarios, objective {result['objective']:.8f}")
        print("Stage        Ref ms   New GPU ms   New CPU ms    Ref/new   CPU/GPU")
        for stage in ("screen", "finish", "total"):
            before = original["gpu"]["median_s"][stage]
            gpu = case["gpu"]["median_s"][stage]
            cpu = case["cpu"]["median_s"][stage]
            print(
                f"{stage:9} {before * 1000:9.2f} {gpu * 1000:12.2f} {cpu * 1000:12.2f} "
                f"{before / gpu:9.2f}x {cpu / gpu:8.2f}x"
            )
    print("\nRatios compare whole paths. The CPU performs the finish in both paths.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument(
        "--reference", type=Path, default=Path(__file__).with_name("reference-860m.json")
    )
    args = parser.parse_args()
    compare(load(args.reference), load(args.run))
