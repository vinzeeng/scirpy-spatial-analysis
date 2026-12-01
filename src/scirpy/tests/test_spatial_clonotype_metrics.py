"""Numerical and barcode-alignment checks for spatial metrics."""

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from mudata import MuData

import scirpy as ir

spatialdata = pytest.importorskip("spatialdata")
SpatialData = spatialdata.SpatialData
PointsModel = spatialdata.models.PointsModel


@pytest.fixture
def data():
    adata = AnnData(
        obs=pd.DataFrame(
            {
                "cc_aa_tcrdist": pd.Categorical(
                    ["a", "a", "a", "b", "b", "c", None, "d"], categories=["a", "b", "c", "d", "unused"]
                )
            },
            index=list("abcdefgh"),
        )
    )
    # Deliberately reordered; h has no matching point, f is non-finite.
    points = pd.DataFrame(
        {"x": [0.0, 3.0, 0.0, 2.0, 2.0, np.inf, 99.0], "y": [4.0, 0.0, 0.0, 2.0, 2.0, 0.0, 99.0]}, index=list("cbadefg")
    )
    return SpatialData(points={"spatial": PointsModel.parse(points)}, tables={"adata": adata})


def test_metrics(data):
    adata = data.tables["adata"]
    adata.uns["existing"] = {"keep": True}
    result = ir.tl.spatial_clonotype_metrics(data)
    assert result is adata.uns["spatial_clonotype_metrics"]
    assert result.index.tolist() == ["a", "b"]
    assert result.loc["a", ["n_cells", "n_cells_spatial", "n_pairs"]].tolist() == [3, 3, 3]
    np.testing.assert_allclose(result.loc["a"].iloc[3:7], [4, 4, 5, 10 / 3])
    assert result.loc["a", "std_pairwise_distance"] == pytest.approx(np.std([3, 4, 5], ddof=0))
    radii = np.linalg.norm(np.array([[0, 0], [3, 0], [0, 4]]) - [1, 4 / 3], axis=1)
    assert result.loc["a", "radius_of_gyration"] == pytest.approx(np.sqrt(np.mean(radii**2)))
    assert result.loc["a", "mean_distance_to_centroid"] == pytest.approx(radii.mean())
    assert result.loc["b"].iloc[3:].eq(0).all()
    assert "spatial" not in adata.obsm
    assert adata.uns["existing"] == {"keep": True}
    assert adata.uns["spatial_clonotype_metrics_params"]["std_ddof"] == 0
    legacy = ir.tl.spatial_clonotype_distance(data)
    pd.testing.assert_series_equal(legacy.mean_pairwise_distance, result.mean_pairwise_distance)
    assert legacy.columns.tolist() == ["n_cells", "n_cells_spatial", "n_distances", "mean_pairwise_distance"]


def test_missing_and_threshold(data):
    result = ir.tl.spatial_clonotype_metrics(data, min_cells=3)
    assert result.index.tolist() == ["a"]
    data.tables["adata"].obs["cc_aa_tcrdist"] = None
    assert ir.tl.spatial_clonotype_metrics(data).empty


@pytest.mark.parametrize("minimum", [True, 0, 1, 2.5])
def test_invalid_threshold(data, minimum):
    with pytest.raises(ValueError, match="min_cells"):
        ir.tl.spatial_clonotype_metrics(data, min_cells=minimum)


def test_duplicate_barcodes(data):
    data.tables["adata"].obs_names = ["a"] * 8
    with pytest.raises(ValueError, match="unique"):
        ir.tl.spatial_clonotype_metrics(data)


@pytest.mark.parametrize("container", ["anndata", "mudata"])
def test_other_containers(container):
    adata = AnnData(obs=pd.DataFrame({"clone": ["a", "a"]}, index=["x", "y"]))
    adata.obsm["xy"] = np.array([[0, 0], [3, 4]])
    data = adata if container == "anndata" else MuData({"airr": adata})
    result = ir.tl.spatial_clonotype_metrics(data, clonotype_key="clone", spatial_key="xy")
    assert result.loc["a", "mean_pairwise_distance"] == 5
    assert result.loc["a", "radius_of_gyration"] == 2.5
    assert result.loc["a", "std_pairwise_distance"] == 0


@pytest.mark.parametrize("missing", [np.nan, np.inf, -np.inf])
def test_nonfinite_coordinates(data, missing):
    points = data.points["spatial"].compute()
    points.loc["c", "x"] = missing
    data.points["spatial"] = PointsModel.parse(points)
    row = ir.tl.spatial_clonotype_metrics(data).loc["a"]
    assert row.n_cells == 3
    assert row.n_cells_spatial == 2
    assert row.n_pairs == 1
    assert row.mean_pairwise_distance == 3
    assert row.std_pairwise_distance == 0


def test_single_materialization(data, monkeypatch):
    points_type = type(data.points["spatial"])
    original = points_type.compute
    calls = []

    def compute(self, *args, **kwargs):
        calls.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(points_type, "compute", compute)
    ir.tl.spatial_clonotype_metrics(data)
    assert len(calls) == 1


def test_roundtrip(data, tmp_path):
    ir.tl.spatial_clonotype_metrics(data)
    path = tmp_path / "metrics.h5ad"
    data.tables["adata"].write_h5ad(path)
    from anndata import read_h5ad

    saved = read_h5ad(path)
    pd.testing.assert_frame_equal(
        saved.uns["spatial_clonotype_metrics"], data.tables["adata"].uns["spatial_clonotype_metrics"]
    )


def test_missing_points(data):
    with pytest.raises(KeyError, match="missing"):
        ir.tl.spatial_clonotype_metrics(data, spatial_key="missing")


def test_handler_with_named_table(data):
    alternate = SpatialData(tables={"receptors": data.tables["adata"]}, points={"spatial": data.points["spatial"]})
    params = ir.util.DataHandler(alternate, table_key="receptors")
    expected = ir.tl.spatial_clonotype_metrics(data)
    pd.testing.assert_frame_equal(ir.tl.spatial_clonotype_metrics(params), expected)
    assert params.adata.uns["spatial_clonotype_metrics_params"]["table_key"] == "receptors"
