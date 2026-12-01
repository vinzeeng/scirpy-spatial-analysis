from typing import TYPE_CHECKING

import awkward as ak
import matplotlib.pyplot as plt
from matplotlib.axes import Axes

from scirpy.util import DataHandler

if TYPE_CHECKING:
    from spatialdata import SpatialData


def spatial_ir_query(
    sdata: "SpatialData",
    tissue: str | None = None,
    antigen: str | None = None,
    *,
    table_key: str = "adata",
    points_key: str = "spatial",
    show: bool = True,
) -> Axes:
    """Plot reference annotations from :func:`scirpy.tl.spatial_ir_query`.

    Parameters
    ----------
    sdata
        SpatialData with reference matches in its AnnData table and
        barcode-indexed Points with X/Y coordinates.
    tissue
        Select the background by the Points column ``cell_type``.
    antigen
        Restrict highlighted matches to this antigen name.
    table_key
        Name of the AnnData table.
    points_key
        Name of the Points element.
    show
        Whether to show the plot.

    Returns
    -------
    matplotlib.axes.Axes
        Spatial reference plot.
    """
    params = DataHandler(sdata, table_key=table_key)
    if params.spatialdata is None:
        raise TypeError("Expected SpatialData.")
    adata = params.adata
    if "spatial_ir_query" not in adata.uns:
        raise ValueError("Run scirpy.tl.spatial_ir_query before plotting.")
    points = sdata.points[points_key].compute()
    if not points.index.is_unique:
        raise ValueError("Spatial cell barcodes must be unique.")
    matches = adata.uns["spatial_ir_query"]
    if "antigen_name" not in matches:
        raise ValueError("Spatial query results must contain antigen_name.")

    if antigen is not None:
        matches = matches[matches["antigen_name"] == antigen]

    airr = adata.obsm["airr"]

    has_tcr = []
    for cell_chains in ak.to_list(airr):
        found = False
        for chain in cell_chains:
            junction = chain.get("junction_aa")
            if isinstance(junction, str) and junction.strip() != "":
                found = True
                break
        has_tcr.append(found)

    tcr_ids = set(adata.obs_names[has_tcr])

    if tissue is None:
        background = points.copy()
    else:
        background = points[points["cell_type"] == tissue].copy()

    tcr_points = points[points.index.isin(tcr_ids)].copy()

    antigen_by_cell = {}

    for cell_id, group in matches.groupby(level=0):
        antigens = sorted(set(group["antigen_name"].dropna()))

        if len(antigens) == 1:
            antigen_by_cell[cell_id] = antigens[0]
        elif len(antigens) > 1:
            antigen_by_cell[cell_id] = "multiple matches"

    tcr_points["label"] = "Cells with TCR"
    for cell_id, label in antigen_by_cell.items():
        if cell_id in tcr_points.index:
            tcr_points.loc[cell_id, "label"] = label

    _, ax = plt.subplots(figsize=(10, 8))

    ax.scatter(
        background["x"],
        background["y"],
        c="lightgray",
        s=8,
        alpha=0.6,
        label=tissue if tissue is not None else "All cells",
    )

    labels = list(tcr_points["label"].unique())

    if "Cells with TCR" in labels:
        labels.remove("Cells with TCR")
        labels = ["Cells with TCR"] + sorted(labels)
    else:
        labels = sorted(labels)

    cmap = plt.get_cmap("tab20")

    color_map = {
        "Cells with TCR": "steelblue",
        "multiple matches": "black",
    }

    antigen_labels = [label for label in labels if label not in {"Cells with TCR", "multiple matches"}]

    for i, label in enumerate(antigen_labels):
        color_map[label] = cmap(i % 20)

    for label in labels:
        subset = tcr_points[tcr_points["label"] == label]

        ax.scatter(
            subset["x"],
            subset["y"],
            s=20 if label != "Cells with TCR" else 12,
            alpha=0.9,
            c=[color_map[label]],
            label=label,
        )

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title("Spatial antigen matches")
    ax.set_aspect("equal")
    ax.invert_xaxis()
    ax.invert_yaxis()
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    if show:
        plt.show()

    return ax
