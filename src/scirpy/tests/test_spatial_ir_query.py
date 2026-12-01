import awkward as ak
import matplotlib.pyplot as plt
import pandas as pd
import pytest

import scirpy as ir

spatialdata = pytest.importorskip("spatialdata")


def _make_airr(cells):
    result = []
    for barcode, sequence, name in cells:
        cell = ir.io.AirrCell(barcode)
        chain = ir.io.AirrCell.empty_chain_dict()
        chain.update(locus="TRA", junction_aa=sequence)
        cell.add_chain(chain)
        cell.add_chain(dict(chain, locus="TRB"))
        cell["antigen_species"] = "virus"
        cell["antigen_name"] = name
        result.append(cell)
    return ir.io.from_airr_cells(result)


@pytest.fixture
def query_and_reference():
    query = _make_airr([("q1", "CASS", ""), ("q2", "CATT", "")])
    reference = _make_airr([("r1", "CASS", "A"), ("r2", "CASS", "B")])
    reference.uns["DB"] = {"name": "test"}
    points = pd.DataFrame({"x": [2.0, 1.0], "y": [3.0, 4.0], "cell_type": ["B", "T_CD8"]}, index=["q2", "q1"])
    data = spatialdata.SpatialData(
        tables={"query": query}, points={"points": spatialdata.models.PointsModel.parse(points)}
    )
    return data, reference


def test_query_and_plot_preserve_matches_and_indices(query_and_reference):
    data, reference = query_and_reference
    query = data.tables["query"]
    with pytest.raises(ValueError, match="Index query chains"):
        ir.tl.spatial_ir_query(data, reference, table_key="query")
    for adata in [query, reference]:
        ir.pp.index_chains(adata, filter=["require_junction_aa"])
    indices = ak.to_list(query.obsm["chain_indices"])
    with pytest.raises(ValueError, match="before plotting"):
        ir.pl.spatial_ir_query(data, table_key="query")
    incomplete = reference[:, :].copy()
    del incomplete.obs["antigen_name"]
    with pytest.raises(ValueError, match="antigen_name"):
        ir.tl.spatial_ir_query(data, incomplete, table_key="query")
    ir.tl.spatial_ir_query(data, reference, table_key="query")
    matches = query.uns["spatial_ir_query"].copy()
    assert matches.index.tolist() == ["q1", "q1"]
    assert set(matches["antigen_name"]) == {"A", "B"}
    assert ak.to_list(query.obsm["chain_indices"]) == indices
    ax = ir.pl.spatial_ir_query(data, tissue="B", table_key="query", points_key="points", show=False)
    try:
        labels = [text.get_text() for text in ax.get_legend().get_texts()]
        assert labels == ["B", "Cells with TCR", "multiple matches"]
        assert ax.collections[-1].get_offsets().tolist() == [[1.0, 4.0]]
    finally:
        plt.close(ax.figure)
    ax = ir.pl.spatial_ir_query(data, antigen="A", table_key="query", points_key="points", show=False)
    try:
        assert ax.get_legend().get_texts()[-1].get_text() == "A"
        pd.testing.assert_frame_equal(query.uns["spatial_ir_query"], matches)
    finally:
        plt.close(ax.figure)
