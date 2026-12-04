"""Native and SEN2SR-Lite vegetation index comparison maps."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio

from affine import Affine
from matplotlib.lines import Line2D

from src.vegetation_indices import (
    INDEX_NAMES,
    DEFAULT_SELECTED_CSV,
    DEFAULT_INDEX_DIR,
    load_geometries,
    reproject_geometry,
)

from src.spatial_analysis import INDEX_DIR as SR_INDEX_DIR

FIGURE_DIR = Path("figures")

COLORS = {
    "V1": "#00BFFF",
    "V2": "#FF8C00",
}


def read_index(path):
    with rasterio.open(path) as src:
        return (
            src.read(1),
            src.transform,
            src.crs,
            src.bounds,
        )


def main():
    selected = pd.read_csv(DEFAULT_SELECTED_CSV)
    geometries, _ = load_geometries()

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    assert len(selected) == 5

    for _, row in selected.iterrows():
        scene = str(row["scene_id"])
        field_date = str(row["field_date"])
        acquisition_date = str(row["acquisition_date"])

        fig, axes = plt.subplots(
            2, 3,
            figsize=(14, 9),
            constrained_layout=True,
        )

        for col, name in enumerate(INDEX_NAMES):
            filename = (
                f"{field_date}_{scene}_{name}.tif"
            )

            native, nt, nc, nb = read_index(
                DEFAULT_INDEX_DIR / filename
            )

            sr, st, sc, sb = read_index(
                SR_INDEX_DIR / filename
            )

            assert nc == sc
            assert sr.shape == (
                native.shape[0] * 4,
                native.shape[1] * 4,
            )
            assert st.almost_equals(
                nt * Affine.scale(0.25)
            )
            assert np.allclose(
                tuple(nb), tuple(sb),
                rtol=0, atol=1e-6,
            )

            projected = {
                variant: reproject_geometry(
                    geometry, "EPSG:4326", nc
                )
                for variant, geometry
                in geometries.items()
            }

            xmin = min(
                g.bounds[0] for g in projected.values()
            ) - 20

            ymin = min(
                g.bounds[1] for g in projected.values()
            ) - 20

            xmax = max(
                g.bounds[2] for g in projected.values()
            ) + 20

            ymax = max(
                g.bounds[3] for g in projected.values()
            ) + 20

            xmin = max(xmin, nb.left)
            ymin = max(ymin, nb.bottom)
            xmax = min(xmax, nb.right)
            ymax = min(ymax, nb.top)

            # Fixed display range across all dates
            # and both resolutions for each index.
            vmin, vmax = 0.0, 1.0

            for r, (array, bounds, label) in enumerate([
                (native, nb, "Native 10 m"),
                (sr, sb, "SEN2SR-Lite 2.5 m"),
            ]):
                ax = axes[r, col]

                extent = [
                    bounds.left - xmin,
                    bounds.right - xmin,
                    bounds.bottom - ymin,
                    bounds.top - ymin,
                ]

                image = ax.imshow(
                    np.ma.masked_invalid(array),
                    extent=extent,
                    origin="upper",
                    interpolation="nearest",
                    cmap="viridis",
                    vmin=vmin,
                    vmax=vmax,
                )

                for variant, geometry in projected.items():
                    x, y = geometry.exterior.xy

                    ax.plot(
                        np.asarray(x) - xmin,
                        np.asarray(y) - ymin,
                        color=COLORS[variant],
                        linewidth=2,
                    )

                    point = geometry.representative_point()

                    ax.text(
                        point.x - xmin,
                        point.y - ymin,
                        variant,
                        color="white",
                        fontsize=10,
                        fontweight="bold",
                        ha="center",
                        va="center",
                        bbox={
                            "facecolor": "black",
                            "alpha": 0.55,
                            "edgecolor": "none",
                        },
                    )

                ax.set_xlim(0, xmax - xmin)
                ax.set_ylim(0, ymax - ymin)
                ax.set_aspect("equal")

                ax.set_title(f"{name} | {label}")
                ax.set_xlabel("Relative Easting (m)")
                ax.set_ylabel("Relative Northing (m)")

            fig.colorbar(
                image,
                ax=axes[:, col],
                shrink=0.75,
                extend="both",
                label=name,
            )

        fig.suptitle(
            "Native and reconstructed vegetation indices\n"
            f"Acquisition: {acquisition_date} | "
            f"Field observation: {field_date}\n"
            "Display range: 0-1; stored values unchanged. "
            "Reconstructed detail is not independently validated.",
            fontsize=12,
        )

        handles = [
            Line2D(
                [0], [0],
                color=COLORS[v],
                linewidth=2,
                label=v,
            )
            for v in ("V1", "V2")
        ]

        axes[0, 0].legend(
            handles=handles,
            loc="upper right",
        )

        output = (
            FIGURE_DIR
            / f"fig_sr_maps_{acquisition_date}.png"
        )

        fig.savefig(
            output,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)

        print("Saved:", output)

    print("\nFive comparative map figures generated.")


if __name__ == "__main__":
    main()
