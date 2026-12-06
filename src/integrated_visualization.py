"""Scientific figures for integrated field and satellite analysis."""

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.dates as mdates


TABLE_DIR = Path("outputs/tables")
FIGURE_DIR = Path("figures")

COLORS = {
    "V1": "#1f77b4",
    "V2": "#ff7f0e",
}

INDICES = ("NDVI", "SAVI", "MSAVI2")

NOTE = (
    "Exploratory analysis - field data confirmed_empirical; "
    "reconstructed indices model-derived with unconfirmed model normalization"
)


def save_figure(fig, filename):

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.text(
        0.5,
        0.015,
        NOTE,
        ha="center",
        fontsize=8,
        color="dimgray",
    )

    fig.tight_layout(
        rect=[0, 0.04, 1, 0.96]
    )

    path = FIGURE_DIR / filename

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("Saved:", path)


def format_dates(ax):

    ax.xaxis.set_major_formatter(
        mdates.DateFormatter("%d %b")
    )

    ax.grid(alpha=0.2)


def thermal_dynamics(df):

    fig, axes = plt.subplots(
        2, 1,
        figsize=(10, 8),
        sharex=True,
    )

    for variant, group in df.groupby("variant"):

        group = group.sort_values("field_date")

        dates = pd.to_datetime(group["field_date"])

        axes[0].errorbar(
            dates,
            group["leaf_temperature_c_mean"],
            yerr=group["leaf_temperature_c_std"],
            marker="o",
            capsize=3,
            color=COLORS[variant],
            label=variant,
        )

        axes[1].plot(
            dates,
            group["delta_temperature_c_mean"],
            marker="o",
            color=COLORS[variant],
            label=variant,
        )

    weather = df.drop_duplicates(
        "field_date"
    ).sort_values("field_date")

    axes[0].plot(
        pd.to_datetime(weather["field_date"]),
        weather["air_temperature_12_14_c"],
        linestyle="--",
        color="black",
        label="Air temperature (12-14 h)",
    )

    axes[0].set_ylabel("Temperature (deg C)")
    axes[0].set_title("Leaf and air temperature")

    axes[1].axhline(
        0,
        color="gray",
        linestyle="--",
    )

    axes[1].set_ylabel("Leaf minus air (deg C)")
    axes[1].set_xlabel("Field observation date")

    for ax in axes:
        ax.legend()
        format_dates(ax)

    fig.suptitle("Thermal dynamics of common bean")

    save_figure(
        fig,
        "fig_integrated_thermal_dynamics.png",
    )


def contrast_dynamics(df):

    dates = pd.to_datetime(df["field_date"])

    fig, axes = plt.subplots(
        4, 1,
        figsize=(10, 12),
        sharex=True,
    )

    axes[0].plot(
        dates,
        df["leaf_temperature_c_mean_difference"],
        marker="o",
        color="black",
    )

    axes[0].set_ylabel("V2 - V1 (deg C)")
    axes[0].set_title("Leaf temperature contrast")

    for ax, index in zip(axes[1:], INDICES):

        for resolution, style, label in (
            ("10m", "--", "Native 10 m"),
            ("2_5m", "-", "Reconstructed 2.5 m"),
        ):

            ax.plot(
                dates,
                df[f"{index}_{resolution}_difference"],
                linestyle=style,
                marker="o",
                label=label,
            )

        ax.axhline(
            0,
            color="gray",
            linewidth=0.8,
        )

        ax.set_ylabel(f"{index} contrast")
        ax.legend()

    for ax in axes:
        format_dates(ax)

    axes[-1].set_xlabel("Field observation date")

    fig.suptitle(
        "Thermal and spectral contrasts: V2 minus V1"
    )

    save_figure(
        fig,
        "fig_integrated_variant_contrasts.png",
    )


def correlation_heatmaps(df):

    fig, axes = plt.subplots(
        2, 2,
        figsize=(13, 9),
    )

    thermal = [
        "leaf_temperature_c_mean",
        "delta_temperature_c_mean",
        "air_temperature_12_14_c",
        "air_tmax_c",
    ]

    labels = [
        "Leaf T",
        "Leaf - air T",
        "Air T",
        "Air Tmax",
    ]

    for ax, (variant, resolution) in zip(
        axes.ravel(),
        [
            ("V1", "10m"),
            ("V1", "2_5m"),
            ("V2", "10m"),
            ("V2", "2_5m"),
        ],
    ):

        subset = df[
            df["variant"].eq(variant)
            & df["resolution"].eq(resolution)
        ]

        matrix = subset.pivot(
            index="index",
            columns="thermal_variable",
            values="pearson_r",
        ).reindex(
            index=INDICES,
            columns=thermal,
        )

        values = matrix.to_numpy()

        ax.imshow(
            values,
            cmap="RdBu_r",
            vmin=-1,
            vmax=1,
            aspect="auto",
        )

        for i in range(3):
            for j in range(4):

                value = values[i, j]

                ax.text(
                    j,
                    i,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    color=(
                        "white"
                        if abs(value) > 0.65
                        else "black"
                    ),
                )

        ax.set_xticks(
            range(4),
            labels,
            rotation=25,
            ha="right",
        )

        ax.set_yticks(
            range(3),
            INDICES,
        )

        label = resolution.replace("_", ".")

        ax.set_title(
            f"{variant} - {label} (n = 5)"
        )

    fig.suptitle(
        "Exploratory Pearson correlation coefficients"
    )

    save_figure(
        fig,
        "fig_integrated_correlation_heatmaps.png",
    )


def loo_sensitivity(df):

    focus = df[
        df["thermal_variable"].eq(
            "leaf_temperature_c_mean"
        )
        & df["method"].eq("pearson_r")
    ]

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    labels = []

    for i, (variant, index) in enumerate(
        [
            (v, idx)
            for v in ("V1", "V2")
            for idx in INDICES
        ]
    ):

        labels.append(f"{variant} {index}")

        for resolution, offset, color in (
            ("10m", -0.13, "#1f77b4"),
            ("2_5m", 0.13, "#ff7f0e"),
        ):

            row = focus[
                focus["variant"].eq(variant)
                & focus["index"].eq(index)
                & focus["resolution"].eq(resolution)
            ].iloc[0]

            y = i + offset

            ax.hlines(
                y,
                row["loo_min"],
                row["loo_max"],
                color=color,
                linewidth=2,
            )

            ax.scatter(
                row["full_correlation"],
                y,
                color=color,
                label=(
                    resolution.replace("_", ".")
                    if i == 0
                    else None
                ),
            )

    ax.set_yticks(
        range(len(labels)),
        labels,
    )

    ax.invert_yaxis()

    ax.axvline(
        0,
        color="gray",
        linestyle="--",
    )

    ax.set_xlim(-1.05, 1.05)
    ax.set_xlabel("Pearson correlation coefficient")
    ax.set_title("Leave-one-date-out sensitivity")
    ax.legend()
    ax.grid(axis="x", alpha=0.2)

    save_figure(
        fig,
        "fig_integrated_loo_sensitivity.png",
    )


def productivity_distributions(df):

    fig, axes = plt.subplots(
        1, 3,
        figsize=(13, 5),
    )

    variables = [
        ("pod_count", "Pods per plant"),
        ("yield_g", "Yield per plant (g)"),
        ("mean_pod_weight_g", "Mean pod weight (g)"),
    ]

    rng = np.random.default_rng(42)

    for ax, (variable, label) in zip(
        axes,
        variables,
    ):

        values = [
            df.loc[
                df["variant"].eq(v),
                variable,
            ].to_numpy()
            for v in ("V1", "V2")
        ]

        ax.boxplot(values)

        for i, (variant, x) in enumerate(
            zip(("V1", "V2"), values),
            start=1,
        ):

            jitter = rng.uniform(
                -0.07,
                0.07,
                len(x),
            )

            ax.scatter(
                i + jitter,
                x,
                color=COLORS[variant],
                alpha=0.65,
                s=18,
            )

        ax.set_xticks(
            [1, 2],
            ["V1", "V2"],
        )

        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=0.2)

    fig.suptitle(
        "Productivity distributions (20 plants per zone)"
    )

    save_figure(
        fig,
        "fig_integrated_productivity.png",
    )


def pod_yield_relationship(df):

    fig, axes = plt.subplots(
        1, 2,
        figsize=(11, 5),
        sharex=True,
        sharey=True,
    )

    for ax, variant in zip(
        axes,
        ("V1", "V2"),
    ):

        group = df[df["variant"].eq(variant)]

        x = group["pod_count"].to_numpy()
        y = group["yield_g"].to_numpy()

        slope, intercept = np.polyfit(
            x, y, 1
        )

        x_line = np.linspace(
            x.min(),
            x.max(),
            100,
        )

        ax.scatter(
            x,
            y,
            color=COLORS[variant],
            alpha=0.8,
        )

        ax.plot(
            x_line,
            slope * x_line + intercept,
            color="black",
            linestyle="--",
        )

        r = np.corrcoef(x, y)[0, 1]

        ax.set_title(
            f"{variant}: r = {r:.3f}, n = {len(x)}"
        )

        ax.set_xlabel("Pods per plant")
        ax.grid(alpha=0.2)

    axes[0].set_ylabel("Yield per plant (g)")

    fig.suptitle(
        "Descriptive pod count and yield relationships"
    )

    save_figure(
        fig,
        "fig_integrated_pod_yield.png",
    )


def main():

    thermal_dynamics(
        pd.read_csv(
            TABLE_DIR / "integrated_field_satellite.csv"
        )
    )

    contrast_dynamics(
        pd.read_csv(
            TABLE_DIR / "variant_contrasts.csv"
        )
    )

    correlation_heatmaps(
        pd.read_csv(
            TABLE_DIR / "thermal_spectral_correlations.csv"
        )
    )

    loo_sensitivity(
        pd.read_csv(
            TABLE_DIR / "correlation_loo_summary.csv"
        )
    )

    productivity = pd.read_csv(
        TABLE_DIR / "productivity_derived.csv"
    )

    productivity_distributions(productivity)

    pod_yield_relationship(productivity)

    print("\n6 SCIENTIFIC FIGURES COMPLETED")


if __name__ == "__main__":
    main()
