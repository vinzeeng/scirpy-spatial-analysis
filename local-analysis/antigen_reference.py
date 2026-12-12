import matplotlib.pyplot as plt
import scanpy as sc
import scirpy as ir

from clonotypes import spatial_axes


def analyze_antigens(
    sdata, points, cluster_zero, reference_path, out, *,
    show_iggytop_all, show_iggytop_tumour_1, show_iggytop_tumour_2_ebna3a,
    show_iggytop_matched_t_cells, show_iggytop_cluster0_all_cells,
):
    # Exakte Sequenztreffer geben Hinweise aus der Referenz.
    ir.tl.spatial_ir_query(sdata, sc.io.read_h5ad(reference_path))
    matches = sdata.tables["adata"].uns["spatial_ir_query"]
    mapped = points.loc[points.index.isin(matches.index)]
    print(f"IggyTop: {len(matches)} Treffer, {matches.index.nunique()} Zellen, {len(mapped)} räumlich")

    for name, tissue, antigen, show_plot in [
        ("all", None, None, show_iggytop_all),
        ("tumour_1", "tumour_1", None, show_iggytop_tumour_1),
        ("tumour_2_ebna3a", "tumour_2", "EBNA3A nuclear protein", show_iggytop_tumour_2_ebna3a),
    ]:
        ax = ir.pl.spatial_ir_query(sdata, tissue=tissue, antigen=antigen, show=False)
        ax.set(xlabel="X (input coordinate units)", ylabel="Y (input coordinate units)")
        ax.figure.savefig(out / f"antigen_reference_{name}.png", dpi=220, bbox_inches="tight")
        if show_plot:
            plt.show(block=True)
        plt.close(ax.figure)

    t_types = ["T_CD4", "T_CD8", "T_reg"]
    background = points.loc[points.cell_type.eq("tumour_1")]
    t_matches = mapped.loc[mapped.cell_type.isin(t_types)]
    zero_points = points.loc[points.index.isin(cluster_zero)]
    hit_rows = matches.loc[matches.index.isin(cluster_zero)]
    hit_rows.to_csv(out / "antigen_reference_cluster0_match_rows.csv", index_label="barcode")
    print(f"IggyTop: {len(t_matches)} räumliche T-Zell-Treffer")
    print(f"IggyTop Cluster 0: {zero_points.index.isin(hit_rows.index).sum()} kartierte Treffer")

    labels = matches.groupby(level=0).antigen_name.agg(antigen_label)
    shown_labels = labels.reindex(t_matches.index.union(zero_points.index)).dropna().unique()
    colors = {label: plt.get_cmap("tab20")(index % 20)
              for index, label in enumerate(sorted(shown_labels))}
    colors.update({"No reference match": "0.65", "Multiple reference annotations": "#171717"})
    for name, cells, show_plot in [
        ("matched_t_cells", t_matches, show_iggytop_matched_t_cells),
        ("cluster0_all_cells", zero_points, show_iggytop_cluster0_all_cells),
    ]:
        cells = cells.assign(antigen=labels.reindex(cells.index).fillna("No reference match"))
        plot_matches(background, cells, colors, out / f"antigen_reference_{name}", show_plot=show_plot)


def antigen_label(names):
    # Ein Barcode kann in der Referenz mehrere unterschiedliche Antigennamen haben.
    names = sorted(set(names.dropna()))
    if len(names) > 1:
        return "Multiple reference annotations"
    return names[0] if names else "Unknown antigen"


def plot_matches(background, cells, colors, output, *, show_plot=False):
    fig, ax = plt.subplots(figsize=(12.4, 6))
    ax.scatter(background.x, background.y, s=13, color="#087F8C", alpha=0.5, label="tumour_1")
    for label, group in cells.groupby("antigen"):
        color = colors[label]
        t_cell = group.cell_type.isin(["T_CD4", "T_CD8", "T_reg"])
        for subset, marker in [(group.loc[t_cell], "o"), (group.loc[~t_cell], "^")]:
            if not subset.empty:
                ax.scatter(subset.x, subset.y, s=25, color=color, marker=marker, label=label)
    spatial_axes(ax)
    handles, names = ax.get_legend_handles_labels()
    unique = dict(zip(names, handles))
    ax.legend(unique.values(), unique.keys(), loc="upper left", bbox_to_anchor=(1.02, 1),
              fontsize=8, frameon=False)
    for extension in (".png", ".svg"):
        fig.savefig(output.with_suffix(extension), dpi=220, bbox_inches="tight")
    if show_plot:
        plt.show(block=True)
    plt.close(fig)
