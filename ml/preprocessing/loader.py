"""Read-only dataset loaders that preserve geographical origin separation."""

from pathlib import Path
import pandas as pd

from ml import config as cfg


def load_mendeley_preprocessed(sector: int, data_dir: Path | None = None) -> pd.DataFrame:
    """Load one Arnesano (Italy) preprocessed zone CSV without modifying source files."""
    if sector not in cfg.SECTOR_METADATA:
        raise ValueError(f"Unsupported sector {sector}; expected one of {list(cfg.SECTOR_METADATA)}.")
    base = data_dir or cfg.MENDELEY_PREPROCESSED_DIR
    path = base / f"dataset_zone_{sector}_preprocessed.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing preprocessed file: {path}")
    df = pd.read_csv(path, parse_dates=["ts"])
    df["sector"] = sector
    df["origin_country"] = "Italy"
    return df


def load_mendeley_merged(sector: int, data_dir: Path | None = None) -> pd.DataFrame:
    """Load one Arnesano (Italy) merged 10-minute grid CSV."""
    if sector not in cfg.SECTOR_METADATA:
        raise ValueError(f"Unsupported sector {sector}; expected one of {list(cfg.SECTOR_METADATA)}.")
    base = data_dir or cfg.MENDELEY_MERGED_DIR
    path = base / f"dataset_zone_{sector}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing merged file: {path}")
    df = pd.read_csv(path, parse_dates=["ts"])
    df["sector"] = sector
    df["origin_country"] = "Italy"
    return df


def load_irrigation_events(data_dir: Path | None = None) -> pd.DataFrame:
    """Load reconstructed irrigation/fertigation events from Arnesano, Italy."""
    base = data_dir or cfg.MENDELEY_EVENTS_DIR
    path = base / "final_irrigation_events.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing irrigation events file: {path}")
    return pd.read_csv(path, parse_dates=["start", "end"])


def load_sector_statistics(data_dir: Path | None = None) -> pd.DataFrame:
    """Load the per-sector irrigation statistics summary CSV."""
    base = data_dir or cfg.MENDELEY_EVENTS_DIR
    path = base / "sector_statistics_report.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing sector statistics report: {path}")
    return pd.read_csv(path)


def parse_nasa_header_lines(path: Path) -> tuple[int, list[str]]:
    """Return (header_end_line_count, header_lines) up to '-END HEADER-'."""
    header_lines: list[str] = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for idx, line in enumerate(handle, start=1):
            stripped = line.strip()
            header_lines.append(stripped)
            if stripped == "-END HEADER-":
                return idx, header_lines
    raise ValueError(f"Could not find '-END HEADER-' marker in {path}")


def load_nasa_power_daily(path: Path | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Load Marrakech (Morocco) NASA POWER daily meteorology cleanly.

    Returns ``(dataframe, header_lines)``. Missing sentinel ``-999`` is
    converted to ``NaN`` and a ``date`` column is parsed from ``YEAR`` + ``DOY``.
    """
    csv_path = path or cfg.NASA_POWER_FILE
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing NASA POWER file: {csv_path}")

    skip_rows, header_lines = parse_nasa_header_lines(csv_path)
    df = pd.read_csv(csv_path, skiprows=skip_rows, na_values=[cfg.NASA_MISSING_SENTINEL])
    df["date"] = pd.to_datetime(
        df["YEAR"].astype(str) + "-" + df["DOY"].astype(str),
        format="%Y-%j",
    )
    df["origin_country"] = "Morocco"
    return df, header_lines
