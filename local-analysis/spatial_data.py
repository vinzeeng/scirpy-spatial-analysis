import awkward as ak
import numpy as np
import pandas as pd
import scanpy as sc
import scirpy as ir
from spatialdata import SpatialData
from spatialdata.models import PointsModel, TableModel


def read_spatial_data(folder):
    # Die Barcodes verbinden Expressionsprofile, Rezeptorsequenzen und Zellpositionen.
    points = pd.read_csv(
        folder / "cluster/HumanMelanomaMultiome_spatial.csv", skiprows=[1], index_col="NAME"
    ).rename(columns={"X": "x", "Y": "y"})
    metadata = pd.read_csv(
        folder / "metadata/HumanMelanomaMultiome_metadata.csv", skiprows=[1], index_col="NAME"
    )
    raw_tcr = pd.read_csv(folder / "other/slidetags_multiome_tcr.csv", index_col="CB")
    expression = next((folder / "expression").glob("*/matrix.mtx.gz")).parent
    adata = sc.io.read_10x_mtx(expression)

    barcodes = (adata.obs_names, points.index, metadata.index, raw_tcr.index)
    if any(not index.is_unique for index in barcodes):
        raise ValueError("Doppelte Zellbarcodes in den Eingabedaten.")
    if not points.index.isin(adata.obs_names).all() or not np.isfinite(points[["x", "y"]]).all().all():
        raise ValueError("Räumliche Punkte ohne Expressionsbarcode oder mit ungültigen Koordinaten.")
    adata.obs = adata.obs.join(metadata)

    cells = []
    for barcode, row in raw_tcr[["alpha", "beta"]].dropna(how="all").iterrows():
        cell = ir.io.AirrCell(barcode)
        for locus, sequence in zip(("TRA", "TRB"), row, strict=True):
            if pd.notna(sequence) and sequence:
                chain = ir.io.AirrCell.empty_chain_dict()
                chain.update(locus=locus, junction_aa=sequence)
                cell.add_chain(chain)
        cells.append(cell)

    receptors = ir.io.from_airr_cells(cells)
    indices = receptors.obs_names.get_indexer(adata.obs_names)
    airr = receptors.obsm["airr"]
    # Für Expressionsprofile ohne TCR-Eintrag eine leere Kettenliste verwenden.
    airr = ak.concatenate([airr, airr[:1, :0]], axis=0)
    adata.obsm["airr"] = airr[indices]
    sdata = SpatialData(
        points={"spatial": PointsModel.parse(points, coordinates={"x": "x", "y": "y"})},
        tables={"adata": TableModel.parse(adata)},
    )
    return sdata, raw_tcr
