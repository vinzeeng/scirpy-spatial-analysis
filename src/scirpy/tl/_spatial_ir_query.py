from typing import TYPE_CHECKING

from anndata import AnnData

import scirpy as ir
from scirpy.util import DataHandler

if TYPE_CHECKING:
    from spatialdata import SpatialData


def spatial_ir_query(sdata: "SpatialData", reference: AnnData, *, table_key: str = "adata") -> None:
    """Store all identity-based CDR3 amino-acid reference matches in the spatial table.

    The reference is supplied explicitly. Results are a DataFrame indexed by query
    barcode in the selected table's ``uns["spatial_ir_query"]``; repeated barcodes
    preserve multiple reference matches. Coordinates are not included.

    Precompute chain indices with :func:`scirpy.pp.index_chains`. Existing
    query indices are reused. Reference chains use Scirpy's normal indexing rules.

    Parameters
    ----------
    sdata
        SpatialData containing indexed query receptors.
    reference
        Reference AnnData containing ``antigen_species`` and ``antigen_name`` in ``obs``.
    table_key
        Name of the query table in SpatialData.

    Matching uses either receptor arm and any indexed chain. These permissive
    sequence matches are reference annotations, not proof of antigen specificity.
    """
    params = DataHandler(sdata, table_key=table_key)
    if params.spatialdata is None:
        raise TypeError("Expected SpatialData.")
    adata = params.adata
    if "chain_indices" not in adata.obsm:
        raise ValueError("Index query chains first with scirpy.pp.index_chains.")
    missing = {"antigen_species", "antigen_name"} - set(reference.obs.columns)
    if missing:
        raise ValueError(f"Reference annotations are missing columns: {sorted(missing)}")

    ir.pp.ir_dist(adata, reference, metric="identity", sequence="aa")
    ir.tl.ir_query(adata, reference, metric="identity", sequence="aa", receptor_arms="any", dual_ir="any")
    adata.uns["spatial_ir_query"] = ir.tl.ir_query_annotate_df(
        adata,
        reference,
        metric="identity",
        sequence="aa",
        include_query_cols=[],
        include_ref_cols=["antigen_species", "antigen_name"],
    )
