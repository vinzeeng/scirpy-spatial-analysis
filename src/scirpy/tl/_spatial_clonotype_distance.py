"""Descriptive spatial metrics for clonotype clusters."""

from numbers import Integral

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist

from scirpy.util import DataHandler

_METRIC_DEFINITIONS = {
    "mean_pairwise_distance": "Arithmetic mean of unordered Euclidean pair distances.",
    "median_pairwise_distance": "Median of unordered Euclidean pair distances.",
    "max_pairwise_distance": "Maximum unordered Euclidean pair distance.",
    "mean_nearest_neighbor_distance": "Mean distance to the nearest other cell in the cluster.",
    "std_pairwise_distance": "Population standard deviation of unordered pair distances (ddof=0).",
    "radius_of_gyration": "Root mean squared Euclidean distance to the geometric centroid.",
    "mean_distance_to_centroid": "Mean Euclidean distance to the geometric centroid.",
}


def _compute_metrics(
    sdata: DataHandler.TYPE, clonotype_key: str, min_cells: int, spatial_key: str, table_key: str, airr_mod: str
) -> tuple[DataHandler, pd.DataFrame]:
    if isinstance(min_cells, bool) or not isinstance(min_cells, Integral) or min_cells < 2:
        raise ValueError("min_cells must be an integer >= 2.")
    params = DataHandler(sdata, airr_mod=airr_mod, table_key=table_key)
    adata = params.adata
    source = params.spatialdata
    if source is not None:
        # Materialize only X/Y, once, and join using cell barcodes rather than row order.
        points = source.points[spatial_key][["x", "y"]].compute()
    else:
        coordinates = np.asarray(adata.obsm[spatial_key])
        if coordinates.shape != (adata.n_obs, 2):
            raise ValueError("Spatial coordinates must have shape (n_cells, 2).")
        points = pd.DataFrame(coordinates, index=adata.obs_names, columns=["x", "y"])
    if not adata.obs_names.is_unique or not points.index.is_unique:
        raise ValueError("Cell barcodes must be unique in both the table and spatial points.")
    labels = adata.obs[clonotype_key]
    try:
        points = points.apply(pd.to_numeric, errors="raise").astype(float)
    except (ValueError, TypeError) as e:
        raise ValueError("Spatial X/Y coordinates must be numeric.") from e
    points = points.loc[np.isfinite(points.to_numpy()).all(axis=1)]
    records = []
    for clonotype_id, cells in labels.dropna().groupby(labels.dropna(), sort=False, observed=True):
        coordinates = points.reindex(cells.index).dropna().to_numpy()
        n = len(coordinates)
        if n < min_cells:
            continue
        # Condensed storage: n*(n-1)/2 values, never an n-by-n distance matrix.
        distances = pdist(coordinates, metric="euclidean")
        centroid_distances = np.linalg.norm(coordinates - coordinates.mean(axis=0), axis=1)
        nearest = cKDTree(coordinates).query(coordinates, k=2)[0][:, 1]
        records.append(
            {
                "clonotype_id": clonotype_id,
                "n_cells": len(cells),
                "n_cells_spatial": n,
                "n_pairs": n * (n - 1) // 2,
                "mean_pairwise_distance": distances.mean(),
                "median_pairwise_distance": np.median(distances, overwrite_input=True),
                "max_pairwise_distance": distances.max(),
                "mean_nearest_neighbor_distance": nearest.mean(),
                "std_pairwise_distance": distances.std(ddof=0),
                "radius_of_gyration": np.sqrt(np.mean(centroid_distances**2)),
                "mean_distance_to_centroid": centroid_distances.mean(),
            }
        )
    columns = ["clonotype_id", "n_cells", "n_cells_spatial", "n_pairs", *_METRIC_DEFINITIONS]
    result = pd.DataFrame(records, columns=columns).set_index("clonotype_id")
    for column in ["n_cells", "n_cells_spatial", "n_pairs"]:
        result[column] = result[column].astype("int64")
    for column in _METRIC_DEFINITIONS:
        result[column] = result[column].astype(float)
    return params, result


def spatial_clonotype_metrics(
    sdata: DataHandler.TYPE,
    clonotype_key: str = "cc_aa_tcrdist",
    min_cells: int = 2,
    *,
    spatial_key: str = "spatial",
    table_key: str = "adata",
    airr_mod: str = "airr",
) -> pd.DataFrame:
    """Compute seven descriptive spatial metrics per clonotype cluster.

    SpatialData coordinates are read from ``points[spatial_key]`` (X/Y) and
    matched to ``tables[table_key].obs[clonotype_key]`` by barcode. Coordinates
    are never copied into the table. AnnData and MuData alternatively use
    ``obsm[spatial_key]`` in their AIRR table (``airr_mod`` for MuData).

    Missing clonotype assignments are ignored. Missing barcodes and non-finite
    coordinates are excluded from spatial calculations, but remain counted in
    ``n_cells``. Only clusters with at least ``min_cells`` valid spatial cells
    are reported; ``min_cells`` must be an integer >= 2. Duplicate barcodes
    raise ValueError. Coincident cells remain distinct nearest neighbors.

    Parameters
    ----------
    sdata
        SpatialData, AnnData, MuData, or a DataHandler.
    clonotype_key
        Observation column containing clonotype assignments.
    min_cells
        Minimum number of cells with valid coordinates per cluster.
    spatial_key
        Points element in SpatialData or ``obsm`` key in AnnData.
    table_key
        AnnData table name in SpatialData. Ignored for a preconfigured DataHandler.
    airr_mod
        AIRR modality in MuData. Ignored for a preconfigured DataHandler.

    Returns
    -------
    pandas.DataFrame
        Per-clonotype metrics, also stored in ``adata.uns["spatial_clonotype_metrics"]``.
        The index is ``clonotype_id``. Count columns are ``n_cells``,
        ``n_cells_spatial`` and ``n_pairs``. Definitions and parameters are stored
        in ``adata.uns["spatial_clonotype_metrics_params"]``.

    Notes
    -----
    Standard deviation uses the population convention (ddof=0). Radius of
    gyration is RMS distance to the centroid, distinct from the mean distance.
    All distances use input coordinate units; no coordinate transforms or
    unit conversions are performed. Analyze separate samples independently.

    Points are loaded once and each cluster's condensed pair distances are
    computed once. Exact pairwise statistics require O(n²) time and memory for
    the largest cluster; nearest-neighbor queries use a cKDTree. No sampling
    or approximation is performed.
    """
    params, result = _compute_metrics(sdata, clonotype_key, min_cells, spatial_key, table_key, airr_mod)
    adata = params.adata
    adata.uns["spatial_clonotype_metrics"] = result
    adata.uns["spatial_clonotype_metrics_params"] = {
        "clonotype_key": clonotype_key,
        "min_cells": int(min_cells),
        "spatial_key": spatial_key,
        "table_key": params._table_key,
        "airr_mod": params._airr_mod if params._airr_mod is not None else airr_mod,
        "coordinate_axes": ["x", "y"],
        "coordinate_units": "input coordinate units",
        "std_ddof": 0,
        "insufficient_cells": "omit clusters below min_cells valid spatial cells",
        "metric_definitions": dict(_METRIC_DEFINITIONS),
    }
    return result


def spatial_clonotype_distance(sdata: DataHandler.TYPE, min_cells: int = 2) -> pd.DataFrame:
    """Return and store mean spatial pairwise distances (legacy API).

    Uses the shared metrics engine while retaining the original result key,
    columns (including ``n_distances``), index and return value.
    """
    params, metrics = _compute_metrics(sdata, "cc_aa_tcrdist", min_cells, "spatial", "adata", "airr")
    result = metrics[["n_cells", "n_cells_spatial", "n_pairs", "mean_pairwise_distance"]].rename(
        columns={"n_pairs": "n_distances"}
    )
    params.adata.uns["spatial_clonotype_distance"] = result
    return result
