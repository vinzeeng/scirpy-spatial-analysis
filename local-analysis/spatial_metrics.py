import matplotlib.pyplot as plt
import scirpy as ir

from clonotypes import CLUSTER_KEY

COORDINATE_UNIT = "input coordinate units"


def analyze_spatial_metrics(sdata, out, *, show_metriken_vergleich, show_metriken_heatmap):
    # Wie dicht liegen die Zellen desselben TCR-Ähnlichkeitsclusters?
    metrics = ir.tl.spatial_clonotype_metrics(sdata, clonotype_key=CLUSTER_KEY, min_cells=2)
    print(f"Sieben räumliche Metriken für {len(metrics)} Cluster")
    metric_labels = {
        "mean_pairwise_distance": "Mean Pairwise Distance",
        "median_pairwise_distance": "Median Pairwise Distance",
        "max_pairwise_distance": "Maximum Pairwise Distance",
        "mean_nearest_neighbor_distance": "Mean Nearest Neighbor Distance",
        "std_pairwise_distance": "Standard Deviation of Distances",
        "radius_of_gyration": "Radius of Gyration",
        "mean_distance_to_centroid": "Mean Distance to Centroid",
    }
    metrics.to_csv(out / "spatial_metrics.csv")
    top_metrics = metrics.sort_index().sort_values("n_cells_spatial", ascending=False, kind="stable").head(20)
    print("Die fünf Cluster mit den meisten räumlich kartierten Zellen")
    print(top_metrics[["n_cells_spatial", "mean_pairwise_distance"]].head().round(1).to_string())

    positions = range(len(top_metrics))
    cluster_tick_labels = [f"{cluster_id} (n={int(count)})"
                           for cluster_id, count in top_metrics.n_cells_spatial.items()]
    fig, ax = plt.subplots(figsize=(13, 5))
    for key in ["mean_pairwise_distance", "mean_nearest_neighbor_distance", "radius_of_gyration"]:
        ax.plot(positions, top_metrics[key], marker="o", markersize=4,
                linewidth=1, label=metric_labels[key])
    ax.set_xticks(positions, cluster_tick_labels, rotation=65, ha="right")
    ax.set(xlabel="Clonotype cluster (n = n_cells_spatial)",
           ylabel=f"Distance ({COORDINATE_UNIT})",
           title="SCP2176 — selected spatial metrics")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "selected_metric_comparison.png", dpi=200, bbox_inches="tight")
    if show_metriken_vergleich:
        plt.show(block=True)
    plt.close(fig)

    comparison = top_metrics[list(metric_labels)]
    minimum = comparison.min()
    span = comparison.max() - minimum
    normalized_metrics = (comparison - minimum) / span.replace(0, 1)

    fig, ax = plt.subplots(figsize=(12, 10))
    heatmap = ax.imshow(normalized_metrics, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(metric_labels)), list(metric_labels.values()), rotation=45, ha="right")
    ax.set_yticks(positions, cluster_tick_labels)
    ax.set(xlabel="Spatial metric", ylabel="Clonotype cluster (n = n_cells_spatial)",
           title="SCP2176 — spatial metrics (min–max scaled per metric)")
    fig.colorbar(heatmap, ax=ax, label="Normalized value (constant metrics = 0)")
    fig.tight_layout()
    fig.savefig(out / "seven_metric_heatmap.png", dpi=200, bbox_inches="tight")
    if show_metriken_heatmap:
        plt.show(block=True)
    plt.close(fig)
