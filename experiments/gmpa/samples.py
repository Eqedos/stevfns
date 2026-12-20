"""Shared inputs for the original GMPA model and its STEVFNs translation."""

from hashlib import sha256
from pathlib import Path

import pandas as pd

BASE_TIMESTEPS = 25 * 24  # One sampled day in each year of the project.
TABLES = ("Location_Parameters.csv", "Asset_Parameters.csv", "System_Parameters.csv")


def _child(parent: Path, name: str) -> Path:
    if not name or name in (".", "..") or Path(name).name != name or "\\" in name:
        raise ValueError(f"Expected a single folder name, got {name!r}")
    folder = parent / name
    if folder.resolve().parent != parent.resolve():
        raise ValueError(f"Folder outside {parent}: {name!r}")
    return folder


def case_folder(root: Path, name: str) -> Path:
    folder = _child(root / "data/case_study", name)
    if not (folder / "Network_Structure.csv").is_file():
        raise ValueError(f"Missing Network_Structure.csv for GMPA case {name!r}")
    return folder


def scenario_folder(case: Path, scenario: str) -> Path:
    folder = _child(case, scenario)
    # Two historical trajectory-only scenarios share all three 2C tables.
    if case.name == "sample_autarky" and scenario in ("1.5C", "3C") and not folder.exists():
        folder = _child(case, "2C")
    for name in TABLES:
        if not (folder / name).is_file():
            raise ValueError(f"Missing {name} for {case.name}/{scenario}")
    return folder


def input_manifest(case: Path, scenarios: list[str]) -> dict[str, str]:
    """Identify custom case tables, including files not tracked by git."""
    paths = [case / "Network_Structure.csv"]
    for scenario in scenarios:
        params = scenario_folder(case, scenario)
        paths.extend(params / name for name in TABLES)
    return {p.relative_to(case).as_posix(): sha256(p.read_bytes()).hexdigest() for p in paths}


def highs_options(
    path: Path | None, output: Path, *, tight_primal: bool = False, tight_dual: bool = False
) -> dict[str, str | bool | float]:
    """Set optional native controls without changing any independent checks."""
    options: dict[str, str | bool | float] = {}
    if tight_primal:
        options["primal_feasibility_tolerance"] = 1e-9
    if tight_dual:
        options["dual_feasibility_tolerance"] = 1e-9
    if path is not None:
        if path.exists() or path.resolve() == output.resolve():
            raise ValueError("Use a new solver log path distinct from the JSON report")
        path.parent.mkdir(parents=True, exist_ok=True)
        options.update(output_flag=True, log_to_console=False, log_file=str(path.resolve()))
    return options


def read_structure(folder: Path, timesteps: int | None) -> pd.DataFrame:
    """Preserve the native schedule unless explicitly resampling a 25-year case."""
    structure = pd.read_csv(folder / "Network_Structure.csv")
    if structure.empty:
        raise ValueError("Expected a nonempty GMPA network")
    if timesteps is None:
        return structure
    if not isinstance(timesteps, int) or timesteps < 1 or timesteps % BASE_TIMESTEPS:
        raise ValueError(f"Expected a positive multiple of {BASE_TIMESTEPS} timesteps")
    if not (structure["Start_Time"].eq(0) & structure["End_Time"].eq(BASE_TIMESTEPS)).all():
        raise ValueError("Expected a common 0 to 600 sampling horizon in the original sample")
    structure["End_Time"] = timesteps
    return structure


def span(structure: pd.DataFrame) -> int:
    """Length of the source schedule, before any changes due to transport delays."""
    return int(structure["End_Time"].max() - structure["Start_Time"].min())
