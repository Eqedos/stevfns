"""Shared inputs for the original GMPA model and its STEVFNs translation."""

from pathlib import Path

import pandas as pd

CASES = ("sample_autarky", "sample_collab", "sample_collab_2", "sample_collab_4")
BASE_TIMESTEPS = 25 * 24  # One sampled day in each year of the project.


def log_options(path: Path | None, output: Path) -> dict[str, str | bool]:
    """Opt in to HiGHS iteration logging without sending logs to the console."""
    if path is None:
        return {}
    if path.exists() or path.resolve() == output.resolve():
        raise ValueError("Use a new solver log path distinct from the JSON report")
    path.parent.mkdir(parents=True, exist_ok=True)
    return {"output_flag": True, "log_to_console": False, "log_file": str(path.resolve())}


def read_structure(folder: Path, timesteps: int) -> pd.DataFrame:
    """Scale only the common sampling horizon, leaving trade schedules intact."""
    if not isinstance(timesteps, int) or timesteps < 1 or timesteps % BASE_TIMESTEPS:
        raise ValueError(f"Expected a positive multiple of {BASE_TIMESTEPS} timesteps")
    structure = pd.read_csv(folder / "Network_Structure.csv")
    if (
        structure.empty
        or not (structure["Start_Time"].eq(0) & structure["End_Time"].eq(BASE_TIMESTEPS)).all()
    ):
        raise ValueError("Expected a common 0 to 600 sampling horizon in the original sample")
    structure["End_Time"] = timesteps
    return structure
