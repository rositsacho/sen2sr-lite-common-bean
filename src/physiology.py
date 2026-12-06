"""Descriptive physiological analysis of the experimental observations.

The analysis is strictly descriptive and exploratory. It:

* computes per-variant and per-date descriptive statistics for leaf temperature
  and leaf-to-air temperature difference,
* computes descriptive productivity statistics for pod count and yield per plant,
* aggregates observations across reproductive phenological stages,
* reports descriptive mean differences between V1 and V2 without causal claims,
* preserves the provenance status in every output table.

The module deliberately does **not**:

* treat repeated leaf measurements as repeated measurements of the same plant,
* link leaf-temperature identifiers (``L*``) with productivity identifiers
  (``P*``) at the plant level,
* compute yield per hectare from the gross polygon area.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from .data_validation import Check

DEFAULT_LEAF_CSV = Path("data/processed/field_leaf_temperature.csv")
DEFAULT_PRODUCTIVITY_CSV = Path("data/processed/productivity.csv")
DEFAULT_TABLE_DIR = Path("outputs/tables")
DEFAULT_FIGURE_DIR = Path("figures")

LEAF_VARIABLES = ("leaf_temperature_c", "delta_temperature_c")
PRODUCTIVITY_VARIABLES = ("pod_count", "yield_g")

VARIANT_COLORS = {"V1": "#1f77b4", "V2": "#ff7f0e"}

SUMMARY_COLUMNS = [
    "variant",
    "field_date",
    "phenological_stage",
    "variable",
    "provenance_status",
    "n",
    "mean",
    "median",
    "std",
    "variance",
    "min",
    "max",
    "q1",
    "q3",
    "iqr",
]

REQUIRED_LEAF_COLUMNS = {
    "variant",
    "field_date",
    "phenological_stage",
    "leaf_temperature_c",
    "delta_temperature_c",
    "provenance_status",
}
REQUIRED_PRODUCTIVITY_COLUMNS = {
    "variant",
    "plant_id",
    "pod_count",
    "yield_g",
    "provenance_status",
}


def load_leaf_temperature(path: str | Path = DEFAULT_LEAF_CSV) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = REQUIRED_LEAF_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Leaf dataset is missing columns: {sorted(missing)}")
    return frame


def load_productivity(path: str | Path = DEFAULT_PRODUCTIVITY_CSV) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = REQUIRED_PRODUCTIVITY_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Productivity dataset is missing columns: {sorted(missing)}")
    return frame


def descriptive_stats(values: Iterable[Any]) -> dict[str, float]:
    """Return descriptive statistics using sample variance (ddof=1)."""
    series = pd.to_numeric(pd.Series(list(values)), errors="coerce").dropna()
    n = int(series.size)
    if n == 0:
        return {
            "n": 0,
            "mean": float("nan"),
            "median": float("nan"),
            "std": float("nan"),
            "variance": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
            "q1": float("nan"),
            "q3": float("nan"),
            "iqr": float("nan"),
        }
    q1 = float(series.quantile(0.25))
    q3 = float(series.quantile(0.75))
    return {
        "n": n,
        "mean": float(series.mean()),
        "median": float(series.median()),
        "std": float(series.std(ddof=1)) if n > 1 else float("nan"),
        "variance": float(series.var(ddof=1)) if n > 1 else float("nan"),
        "min": float(series.min()),
        "max": float(series.max()),
        "q1": q1,
        "q3": q3,
        "iqr": q3 - q1,
    }


def _provenance_label(series: pd.Series) -> str:
    unique = sorted({str(value) for value in series.dropna()})
    if not unique:
        return "missing"
    if len(unique) == 1:
        return unique[0]
    return "mixed(" + ";".join(unique) + ")"


def build_leaf_summary(leaf: pd.DataFrame) -> pd.DataFrame:
    """Descriptive statistics by variant and field date."""
    records: list[dict[str, Any]] = []
    for (variant, field_date), group in leaf.groupby(
        ["variant", "field_date"], sort=True
    ):
        phenology = group["phenological_stage"].iloc[0]
        provenance = _provenance_label(group["provenance_status"])
        for variable in LEAF_VARIABLES:
            stats = descriptive_stats(group[variable])
            records.append(
                {
                    "variant": variant,
                    "field_date": field_date,
                    "phenological_stage": phenology,
                    "variable": variable,
                    "provenance_status": provenance,
                    **stats,
                }
            )
    return pd.DataFrame.from_records(records, columns=SUMMARY_COLUMNS)


def build_phenology_summary(leaf: pd.DataFrame) -> pd.DataFrame:
    """Descriptive statistics aggregated across dates within each phenological stage."""
    records: list[dict[str, Any]] = []
    for (variant, stage), group in leaf.groupby(
        ["variant", "phenological_stage"], sort=True
    ):
        provenance = _provenance_label(group["provenance_status"])
        n_dates = int(group["field_date"].nunique())
        for variable in LEAF_VARIABLES:
            stats = descriptive_stats(group[variable])
            records.append(
                {
                    "variant": variant,
                    "phenological_stage": stage,
                    "variable": variable,
                    "provenance_status": provenance,
                    "n_dates": n_dates,
                    **stats,
                }
            )
    columns = [
        "variant",
        "phenological_stage",
        "variable",
        "provenance_status",
        "n_dates",
    ] + SUMMARY_COLUMNS[5:]
    return pd.DataFrame.from_records(records, columns=columns)


def build_productivity_summary(productivity: pd.DataFrame) -> pd.DataFrame:
    """Descriptive productivity statistics by variant."""
    records: list[dict[str, Any]] = []
    for variant, group in productivity.groupby("variant", sort=True):
        provenance = _provenance_label(group["provenance_status"])
        for variable in PRODUCTIVITY_VARIABLES:
            stats = descriptive_stats(group[variable])
            records.append(
                {
                    "variant": variant,
                    "variable": variable,
                    "provenance_status": provenance,
                    **stats,
                }
            )
    return pd.DataFrame.from_records(records)


def build_variant_differences(leaf: pd.DataFrame) -> pd.DataFrame:
    """Descriptive V1 minus V2 mean differences (no causal interpretation)."""
    records: list[dict[str, Any]] = []
    for field_date, group in leaf.groupby("field_date", sort=True):
        phenology = group["phenological_stage"].iloc[0]
        provenance = _provenance_label(group["provenance_status"])
        for variable in LEAF_VARIABLES:
            v1_stats = descriptive_stats(
                group.loc[group["variant"] == "V1", variable]
            )
            v2_stats = descriptive_stats(
                group.loc[group["variant"] == "V2", variable]
            )
            if v1_stats["n"] > 0 and v2_stats["n"] > 0:
                difference = v1_stats["mean"] - v2_stats["mean"]
            else:
                difference = float("nan")
            records.append(
                {
                    "field_date": field_date,
                    "phenological_stage": phenology,
                    "variable": variable,
                    "provenance_status": provenance,
                    "v1_n": v1_stats["n"],
                    "v1_mean": v1_stats["mean"],
                    "v2_n": v2_stats["n"],
                    "v2_mean": v2_stats["mean"],
                    "descriptive_mean_difference_v1_minus_v2": difference,
                }
            )
    return pd.DataFrame.from_records(records)


def validate_inputs(
    leaf: pd.DataFrame, productivity: pd.DataFrame
) -> list[Check]:
    """Validate the input datasets used by the physiological analysis."""
    checks: list[Check] = []

    def add(name: str, passed: bool, detail: str = "", severity: str = "error") -> None:
        checks.append(Check(name, passed, detail, severity))

    add("leaf_row_count", len(leaf) == 240, f"got {len(leaf)}")
    add(
        "productivity_row_count",
        len(productivity) == 40,
        f"got {len(productivity)}",
    )
    add(
        "leaf_provenance_present",
        "provenance_status" in leaf.columns
        and leaf["provenance_status"].notna().all(),
    )
    add(
        "productivity_provenance_present",
        "provenance_status" in productivity.columns
        and productivity["provenance_status"].notna().all(),
    )
    add(
        "leaf_values_complete",
        leaf[list(LEAF_VARIABLES)].notna().all().all(),
    )
    add(
        "productivity_values_complete",
        productivity[list(PRODUCTIVITY_VARIABLES)].notna().all().all(),
    )
    return checks


def write_tables(
    tables: dict[str, pd.DataFrame], output_dir: str | Path = DEFAULT_TABLE_DIR
) -> dict[str, Path]:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for name, frame in tables.items():
        path = directory / f"{name}.csv"
        frame.to_csv(path, index=False, encoding="utf-8")
        paths[name] = path
    return paths


def _prepare_matplotlib() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "legend.fontsize": 10,
            "figure.dpi": 100,
            "savefig.dpi": 300,
            "font.family": "DejaVu Sans",
        }
    )
    return plt


def _provenance_note(frame: pd.DataFrame) -> str:
    status = _provenance_label(frame["provenance_status"])
    if status == "confirmed_empirical":
        return "Field data provenance: confirmed_empirical (confirmed by data owner)"
    return f"Data provenance: {status} (not empirically confirmed)"


def _add_provenance_note(figure: Any, frame: pd.DataFrame) -> None:
    figure.text(
        0.5,
        0.005,
        _provenance_note(frame),
        ha="center",
        va="bottom",
        fontsize=8,
        color="dimgray",
    )


def _boxplot_by_date(
    frame: pd.DataFrame,
    variable: str,
    ylabel: str,
    title: str,
    output_path: str | Path,
) -> Path:
    plt = _prepare_matplotlib()
    from matplotlib.patches import Patch

    dates = sorted(frame["field_date"].unique())
    variants = ["V1", "V2"]
    width = 0.35
    figure, axis = plt.subplots(figsize=(10, 5))
    for index, variant in enumerate(variants):
        data = [
            frame.loc[
                (frame["variant"] == variant) & (frame["field_date"] == date),
                variable,
            ]
            .dropna()
            .to_numpy()
            for date in dates
        ]
        positions = [x + (index - 0.5) * width for x in range(len(dates))]
        box = axis.boxplot(
            data,
            positions=positions,
            widths=width,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "black"},
        )
        for patch in box["boxes"]:
            patch.set_facecolor(VARIANT_COLORS[variant])
            patch.set_alpha(0.6)
    axis.set_xticks(range(len(dates)))
    axis.set_xticklabels(dates, rotation=45, ha="right")
    axis.set_xlabel("Field observation date")
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    handles = [
        Patch(facecolor=VARIANT_COLORS[v], alpha=0.6, label=v) for v in variants
    ]
    axis.legend(handles=handles, title="Variant")
    figure.tight_layout()
    _add_provenance_note(figure, frame)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    return path


def plot_leaf_temperature_boxplots(
    leaf: pd.DataFrame, output_path: str | Path = DEFAULT_FIGURE_DIR
) -> Path:
    return _boxplot_by_date(
        leaf,
        "leaf_temperature_c",
        "Leaf temperature (°C)",
        "Leaf temperature by variant and observation date",
        Path(output_path) / "fig_leaf_temperature_boxplots.png",
    )


def plot_delta_temperature_boxplots(
    leaf: pd.DataFrame, output_path: str | Path = DEFAULT_FIGURE_DIR
) -> Path:
    return _boxplot_by_date(
        leaf,
        "delta_temperature_c",
        "Leaf-to-air temperature difference ΔT (°C)",
        "Leaf-to-air temperature difference by variant and date",
        Path(output_path) / "fig_delta_temperature_boxplots.png",
    )


def plot_temperature_profiles(
    leaf: pd.DataFrame, output_path: str | Path = DEFAULT_FIGURE_DIR
) -> Path:
    plt = _prepare_matplotlib()
    dates = sorted(leaf["field_date"].unique())
    positions = list(range(len(dates)))
    weather = (
        leaf.sort_values("field_date")
        .groupby("field_date")[
            ["air_tmin_c", "air_tmax_c", "air_temperature_12_14_c"]
        ]
        .first()
    )
    figure, axis = plt.subplots(figsize=(10, 5))
    axis.plot(
        positions,
        weather.loc[dates, "air_tmax_c"],
        marker="o",
        color="#d62728",
        label="Air Tmax",
    )
    axis.plot(
        positions,
        weather.loc[dates, "air_temperature_12_14_c"],
        marker="s",
        color="#9467bd",
        label="Air T 12–14h",
    )
    axis.plot(
        positions,
        weather.loc[dates, "air_tmin_c"],
        marker="^",
        color="#2ca02c",
        label="Air Tmin",
    )
    for variant in ["V1", "V2"]:
        means = []
        stds = []
        for date in dates:
            values = leaf.loc[
                (leaf["variant"] == variant) & (leaf["field_date"] == date),
                "leaf_temperature_c",
            ].dropna()
            means.append(values.mean())
            stds.append(values.std(ddof=1))
        axis.errorbar(
            positions,
            means,
            yerr=stds,
            marker="D",
            capsize=3,
            color=VARIANT_COLORS[variant],
            label=f"Mean leaf temperature {variant}",
        )
    axis.set_xticks(positions)
    axis.set_xticklabels(dates, rotation=45, ha="right")
    axis.set_xlabel("Field observation date")
    axis.set_ylabel("Temperature (°C)")
    axis.set_title("Air and leaf temperature profiles")
    axis.legend(loc="best", fontsize=9)
    figure.tight_layout()
    _add_provenance_note(figure, leaf)
    path = Path(output_path) / "fig_temperature_temporal_profiles.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    return path


def plot_productivity_boxplots(
    productivity: pd.DataFrame, output_path: str | Path = DEFAULT_FIGURE_DIR
) -> Path:
    plt = _prepare_matplotlib()
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    specifications = [
        ("pod_count", "Pod count per plant", "Pod count distribution"),
        ("yield_g", "Yield per plant (g)", "Yield per plant distribution"),
    ]
    for axis, (variable, ylabel, title) in zip(axes, specifications):
        variants = ["V1", "V2"]
        data = [
            productivity.loc[productivity["variant"] == v, variable]
            .dropna()
            .to_numpy()
            for v in variants
        ]
        box = axis.boxplot(
            data,
            tick_labels=variants,
            patch_artist=True,
            showfliers=True,
            medianprops={"color": "black"},
        )
        for patch, variant in zip(box["boxes"], variants):
            patch.set_facecolor(VARIANT_COLORS[variant])
            patch.set_alpha(0.6)
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        axis.set_xlabel("Variant")
    figure.tight_layout()
    _add_provenance_note(figure, productivity)
    path = Path(output_path) / "fig_productivity_boxplots.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    return path


def plot_phenology_timeline(
    leaf: pd.DataFrame, output_path: str | Path = DEFAULT_FIGURE_DIR
) -> Path:
    plt = _prepare_matplotlib()
    stages = (
        leaf[["field_date", "phenological_stage"]]
        .drop_duplicates()
        .sort_values("field_date")
    )
    figure, axis = plt.subplots(figsize=(11, 3.2))
    axis.plot(
        range(len(stages)), [0] * len(stages), color="black", linewidth=1.5
    )
    axis.scatter(range(len(stages)), [0] * len(stages), color="#1f77b4", s=60, zorder=3)
    for index, (_, row) in enumerate(stages.iterrows()):
        axis.text(
            index,
            0.08 if index % 2 == 0 else -0.12,
            f"{row['field_date']}\n{row['phenological_stage']}",
            ha="center",
            va="bottom" if index % 2 == 0 else "top",
            fontsize=8.5,
        )
    axis.set_ylim(-0.5, 0.5)
    axis.set_yticks([])
    axis.set_xticks([])
    axis.set_title("Phenological timeline of field observations")
    axis.set_xlabel("Chronological order (left to right)")
    figure.tight_layout()
    _add_provenance_note(figure, leaf)
    path = Path(output_path) / "fig_phenology_timeline.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    return path


def format_checks(checks: Iterable[Check]) -> str:
    lines = []
    for check in checks:
        status = "PASS" if check.passed else "FAIL"
        line = f"[{status}] {check.name}"
        if check.detail:
            line += f" -- {check.detail}"
        if check.severity != "error":
            line += f" ({check.severity})"
        lines.append(line)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--leaf-csv", default=str(DEFAULT_LEAF_CSV))
    parser.add_argument("--productivity-csv", default=str(DEFAULT_PRODUCTIVITY_CSV))
    parser.add_argument("--table-dir", default=str(DEFAULT_TABLE_DIR))
    parser.add_argument("--figure-dir", default=str(DEFAULT_FIGURE_DIR))
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)

    leaf = load_leaf_temperature(args.leaf_csv)
    productivity = load_productivity(args.productivity_csv)
    checks = validate_inputs(leaf, productivity)
    print(format_checks(checks))
    if any(check.severity == "error" and not check.passed for check in checks):
        print("ERROR: input validation failed; outputs were not written.")
        return 1

    tables = {
        "leaf_temperature_summary": build_leaf_summary(leaf),
        "phenology_stage_summary": build_phenology_summary(leaf),
        "productivity_summary": build_productivity_summary(productivity),
        "variant_differences": build_variant_differences(leaf),
    }
    paths = write_tables(tables, args.table_dir)
    for name, path in paths.items():
        print(f"Wrote table {name}: {path}")

    if not args.no_figures:
        figures = [
            plot_leaf_temperature_boxplots(leaf, args.figure_dir),
            plot_delta_temperature_boxplots(leaf, args.figure_dir),
            plot_temperature_profiles(leaf, args.figure_dir),
            plot_productivity_boxplots(productivity, args.figure_dir),
            plot_phenology_timeline(leaf, args.figure_dir),
        ]
        for path in figures:
            print(f"Wrote figure: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
