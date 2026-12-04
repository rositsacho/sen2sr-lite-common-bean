"""Scientific visualizations for native and reconstructed indices."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

TABLE_DIR = Path("outputs/tables")
FIGURE_DIR = Path("figures")

INDEX_NAMES = ("NDVI", "SAVI", "MSAVI2")

COLORS = {
    "V1": "#1f77b4",
    "V2": "#ff7f0e",
}

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "savefig.dpi": 300,
    "font.family": "DejaVu Sans",
})


def save_figure(fig, name):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    path = FIGURE_DIR / name

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)
    print("Saved:", path)


def plot_temporal_comparison(df):
    fig, axes = plt.subplots(
        3, 1, figsize=(10, 12), sharex=True
    )

    for ax, name in zip(axes, INDEX_NAMES):
        subset = df[df["index"] == name]

        for variant in ("V1", "V2"):
            rows = subset[
                subset["variant"] == variant
            ].sort_values("acquisition_date")

            dates = pd.to_datetime(
                rows["acquisition_date"]
            )

            ax.plot(
                dates,
                rows["area_weighted_mean_10m"],
                color=COLORS[variant],
                marker="o",
                linestyle="-",
                label=f"{variant} - Native 10 m",
            )

            ax.plot(
                dates,
                rows["area_weighted_mean_2_5m"],
                color=COLORS[variant],
                marker="x",
                linestyle="--",
                label=f"{variant} - SEN2SR-Lite 2.5 m",
            )

        ax.set_ylabel(name)
        ax.set_title(f"{name}: area-weighted zonal means")
        ax.grid(alpha=0.2)
        ax.legend(ncol=2)

    axes[-1].xaxis.set_major_formatter(
        mdates.DateFormatter("%d %b")
    )

    axes[-1].set_xlabel("Satellite acquisition date")

    fig.suptitle(
        "Temporal comparison of vegetation indices",
        fontsize=15,
    )

    fig.text(
        0.5, 0.005,
        "Five acquisitions; connecting lines are visual guides. "
        "No independent spatial validation.",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(rect=(0, 0.025, 1, 0.96))

    save_figure(
        fig, "fig_sr_temporal_comparison.png"
    )


def plot_resolution_agreement(df):
    fig, axes = plt.subplots(
        1, 3, figsize=(15, 5)
    )

    for ax, name in zip(axes, INDEX_NAMES):
        subset = df[df["index"] == name]

        x = subset["area_weighted_mean_10m"]
        y = subset["area_weighted_mean_2_5m"]

        low = min(x.min(), y.min())
        high = max(x.max(), y.max())

        margin = max((high - low) * 0.08, 0.001)

        limits = [
            low - margin,
            high + margin,
        ]

        ax.plot(
            limits, limits,
            color="gray",
            linestyle="--",
            label="1:1 line",
        )

        for variant in ("V1", "V2"):
            rows = subset[
                subset["variant"] == variant
            ]

            ax.scatter(
                rows["area_weighted_mean_10m"],
                rows["area_weighted_mean_2_5m"],
                color=COLORS[variant],
                label=variant,
                s=45,
            )

        ax.set_xlim(limits)
        ax.set_ylim(limits)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(name)
        ax.set_xlabel("Native 10 m")
        ax.set_ylabel("SEN2SR-Lite 2.5 m")
        ax.legend()
        ax.grid(alpha=0.2)

    fig.suptitle(
        "Agreement between spatial resolutions",
        fontsize=15,
    )

    fig.text(
        0.5, 0.01,
        "Area-weighted means; ten zone-date comparisons "
        "per index. Agreement is not accuracy.",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(rect=(0, 0.04, 1, 0.94))

    save_figure(
        fig, "fig_sr_resolution_agreement.png"
    )


def plot_decomposition(metrics):
    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(INDEX_NAMES))
    width = 0.24

    for i, component in enumerate(
        ("radiometric", "nonlinear", "total")
    ):
        values = (
            metrics[
                metrics["component"] == component
            ]
            .set_index("index")
            .loc[list(INDEX_NAMES), "MAE"]
        )

        bars = ax.bar(
            x + (i - 1) * width,
            values,
            width,
            label=component.capitalize(),
        )

        ax.bar_label(
            bars,
            fmt="%.5f",
            fontsize=8,
            padding=3,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(INDEX_NAMES)
    ax.set_ylabel("Mean absolute difference")
    ax.set_title(
        "Radiometric and nonlinear aggregation components"
    )
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    ax.margins(y=0.15)

    fig.text(
        0.5, 0.01,
        "65 native pixel-date pairs per index; "
        "descriptive statistics only.",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(rect=(0, 0.04, 1, 1))

    save_figure(
        fig, "fig_sr_nonlinear_decomposition.png"
    )


def plot_zonal_metrics(metrics):
    fig, ax = plt.subplots(figsize=(9, 5))

    ordered = metrics.set_index("index").loc[
        list(INDEX_NAMES)
    ]

    x = np.arange(len(INDEX_NAMES))
    width = 0.35

    for i, metric in enumerate(("MAE", "RMSE")):
        bars = ax.bar(
            x + (i - 0.5) * width,
            ordered[metric],
            width,
            label=metric,
        )

        ax.bar_label(
            bars,
            fmt="%.6f",
            fontsize=9,
            padding=3,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(INDEX_NAMES)
    ax.set_ylabel("Index difference")
    ax.set_title(
        "Zonal consistency across spatial resolutions"
    )
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    ax.margins(y=0.18)

    fig.text(
        0.5, 0.01,
        "Ten zone-date comparisons per index. "
        "No independent reference imagery.",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(rect=(0, 0.04, 1, 1))

    save_figure(
        fig, "fig_sr_zonal_consistency.png"
    )


def main():
    comparison = pd.read_csv(
        TABLE_DIR / "resolution_comparison.csv"
    )

    zonal_metrics = pd.read_csv(
        TABLE_DIR / "resolution_comparison_metrics.csv"
    )

    decomposition = pd.read_csv(
        TABLE_DIR / "nonlinear_aggregation_metrics.csv"
    )

    assert len(comparison) == 30
    assert len(zonal_metrics) == 3
    assert len(decomposition) == 9

    plot_temporal_comparison(comparison)
    plot_resolution_agreement(comparison)
    plot_decomposition(decomposition)
    plot_zonal_metrics(zonal_metrics)

    print("\nFour scientific figures generated.")


if __name__ == "__main__":
    main()
