import matplotlib.pyplot as plt
import scirpy as ir

CLUSTER_KEY = "cc_aa_tcrdist"


def analyze_clonotypes(
    sdata, points, out, *,
    show_klonotyp_netzwerk, show_zellpositionen, show_cluster_0, show_ausgewaehlte_cluster,
):
    # TCRdist gruppiert Zellen anhand ähnlicher Rezeptorsequenzen.
    ir.pp.index_chains(sdata, filter=["require_junction_aa"])
    ir.tl.chain_qc(sdata)
    ir.pp.ir_dist(sdata, sequence="aa", metric="tcrdist", n_jobs=1)
    ir.tl.define_clonotype_clusters(
        sdata, sequence="aa", metric="tcrdist", receptor_arms="any", dual_ir="primary_only"
    )

    adata = sdata.tables["adata"]
    labels = adata.obs[CLUSTER_KEY]
    cluster_zero = labels.eq("0")
    spatial_labels = labels.reindex(points.index)
    zero_points = points.loc[spatial_labels.eq("0")]
    print(f"{labels.notna().sum()} Zellen mit Cluster, {labels.nunique()} Cluster")
    print(f"Cluster 0: {cluster_zero.sum()} Zellen, davon {len(zero_points)} räumlich")
    print("Die fünf größten Ähnlichkeitscluster")
    largest = labels.value_counts().head(5)
    print(largest.rename_axis("Cluster").rename("Zellen").to_string())

    layout = dict(sequence="aa", metric="tcrdist", clonotype_key=CLUSTER_KEY,
                  min_cells=1, min_nodes=1, base_size=8, size_power=0.5)
    ir.tl.clonotype_network(sdata, **layout)
    fig, ax = plt.subplots(figsize=(12, 9))
    ir.pl.clonotype_network(
        sdata, color=CLUSTER_KEY, ax=ax, show_labels=False, show_legend=False,
        show_size_legend=False, title="",
    )
    fig.savefig(out / "scp2176_all_clonotype_clusters.png", dpi=300, bbox_inches="tight")
    if show_klonotyp_netzwerk:
        plt.show(block=True)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 9))
    for _, cells in points.groupby("cell_type"):
        ax.scatter(cells.x, cells.y, s=8, alpha=0.7)
    ax.grid(alpha=0.2)
    spatial_axes(ax)
    fig.savefig(out / "scp2176_all_spatial_points.png", dpi=300, bbox_inches="tight")
    if show_zellpositionen:
        plt.show(block=True)
    plt.close(fig)

    mask = cluster_zero.to_numpy(dtype=bool, na_value=False)
    ir.tl.clonotype_network(adata, **layout, mask_obs=mask, key_added="cluster_zero")
    fig, (network_ax, spatial_ax) = plt.subplots(1, 2, figsize=(17, 7))
    ir.pl.clonotype_network(sdata, basis="cluster_zero", ax=network_ax, show_labels=False,
                            show_legend=False, title="SCP2176 – Cluster 0 receptor network")
    spatial_ax.scatter(points.x, points.y, s=7, color="lightgrey", label="All mapped cells")
    spatial_ax.scatter(zero_points.x, zero_points.y, s=16, color="#087F8C",
                       label=f"Cluster 0 ({len(zero_points)} mapped cells)")
    spatial_ax.set_title("SCP2176 – Cluster 0 tissue coordinates")
    spatial_axes(spatial_ax)
    spatial_ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)
    fig.tight_layout()
    for extension in ("png", "svg"):
        fig.savefig(out / f"scp2176_cluster0_comparison_scirpy.{extension}", dpi=300)
    fig.canvas.draw()
    for ax, name in [(network_ax, "receptor_network"), (spatial_ax, "spatial")]:
        box = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted())
        for extension in ("png", "svg"):
            fig.savefig(out / f"scp2176_cluster0_{name}_scirpy.{extension}", dpi=300,
                        bbox_inches=box.expanded(1.05, 1.06))
    if show_cluster_0:
        plt.show(block=True)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(points.x, points.y, s=8, color="lightgrey", label="All mapped cells")
    for cluster in spatial_labels.value_counts().head(5).index:
        cells = points.loc[spatial_labels.eq(cluster)]
        ax.scatter(cells.x, cells.y, s=18, label=f"Cluster {cluster} (n={len(cells)})")
    spatial_axes(ax)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.savefig(out / "selected_spatial_clonotypes.png", dpi=220, bbox_inches="tight")
    if show_ausgewaehlte_cluster:
        plt.show(block=True)
    plt.close(fig)
    return adata.obs_names[cluster_zero]


def spatial_axes(ax):
    ax.set(xlabel="X (input coordinate units)", ylabel="Y (input coordinate units)", aspect="equal")
    ax.invert_xaxis()
    ax.invert_yaxis()
