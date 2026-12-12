from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.backends import backend_registry

from antigen_reference import analyze_antigens
from clonotypes import analyze_clonotypes
from spatial_data import read_spatial_data
from spatial_metrics import analyze_spatial_metrics
from tumour_regions import analyze_tumour_regions

# True öffnet das Fenster. Die Dateien werden immer gespeichert.
SHOW_KLONOTYP_NETZWERK = False
SHOW_ZELLPOSITIONEN = False
SHOW_CLUSTER_0 = False
SHOW_AUSGEWAEHLTE_CLUSTER = False

SHOW_METRIKEN_VERGLEICH = False
SHOW_METRIKEN_HEATMAP = False

SHOW_IGGYTOP_ALL = False
SHOW_IGGYTOP_TUMOUR_1 = False
SHOW_IGGYTOP_TUMOUR_2_EBNA3A = False
SHOW_IGGYTOP_MATCHED_T_CELLS = False
SHOW_IGGYTOP_CLUSTER0_ALL_CELLS = False

SHOW_TUMORPOPULATIONEN = False
SHOW_TCR_PAARE = True

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "presentation/figures"
TUMOUR_RESULTS = ROOT / "analysis/tumour_region_tcr"


def main():
    if (
        SHOW_KLONOTYP_NETZWERK or
        SHOW_ZELLPOSITIONEN or
        SHOW_CLUSTER_0 or
        SHOW_AUSGEWAEHLTE_CLUSTER or
        SHOW_METRIKEN_VERGLEICH or
        SHOW_METRIKEN_HEATMAP or
        SHOW_IGGYTOP_ALL or
        SHOW_IGGYTOP_TUMOUR_1 or
        SHOW_IGGYTOP_TUMOUR_2_EBNA3A or
        SHOW_IGGYTOP_MATCHED_T_CELLS or
        SHOW_IGGYTOP_CLUSTER0_ALL_CELLS or
        SHOW_TUMORPOPULATIONEN or
        SHOW_TCR_PAARE
    ):
        _, gui = backend_registry.resolve_backend(plt.get_backend())
        if sys.platform == "darwin" and gui in {"macosx", "headless"}:
            plt.switch_backend("TkAgg")
        elif gui == "headless":
            raise SystemExit("Grafikfenster brauchen ein interaktives Matplotlib-Backend.")
        print(f"Matplotlib: {plt.get_backend()}")
        print("Schließe jeweils das Grafikfenster, um weiterzumachen.")
    else:
        plt.switch_backend("Agg")

    FIGURES.mkdir(parents=True, exist_ok=True)
    TUMOUR_RESULTS.mkdir(parents=True, exist_ok=True)

    print("\n--- SCP2176: Datensatz ---")
    sdata, raw_tcr = read_spatial_data(ROOT / "SCP2176")
    points = sdata.points["spatial"].compute().sort_index()
    print(f"{sdata.tables['adata'].n_obs} Expressionsprofile, {len(points)} räumliche Zellen")

    print("\n--- TCR-Ähnlichkeitscluster ---")
    cluster_zero = analyze_clonotypes(sdata, points, FIGURES,
        show_klonotyp_netzwerk=SHOW_KLONOTYP_NETZWERK,
        show_zellpositionen=SHOW_ZELLPOSITIONEN,
        show_cluster_0=SHOW_CLUSTER_0,
        show_ausgewaehlte_cluster=SHOW_AUSGEWAEHLTE_CLUSTER,
    )
    print("\n--- Sieben räumliche Metriken ---")
    analyze_spatial_metrics(sdata, FIGURES,
        show_metriken_vergleich=SHOW_METRIKEN_VERGLEICH,
        show_metriken_heatmap=SHOW_METRIKEN_HEATMAP,
    )
    print("\n--- IggyTop-Referenz ---")
    analyze_antigens(sdata, points, cluster_zero, ROOT / "iggytop.h5ad", FIGURES,
        show_iggytop_all=SHOW_IGGYTOP_ALL,
        show_iggytop_tumour_1=SHOW_IGGYTOP_TUMOUR_1,
        show_iggytop_tumour_2_ebna3a=SHOW_IGGYTOP_TUMOUR_2_EBNA3A,
        show_iggytop_matched_t_cells=SHOW_IGGYTOP_MATCHED_T_CELLS,
        show_iggytop_cluster0_all_cells=SHOW_IGGYTOP_CLUSTER0_ALL_CELLS,
    )
    print("\n--- TCR-Paare bei tumour_1 und tumour_2 ---")
    analyze_tumour_regions(points, raw_tcr, TUMOUR_RESULTS,
        show_tumorpopulationen=SHOW_TUMORPOPULATIONEN,
        show_tcr_paare=SHOW_TCR_PAARE,
    )


if __name__ == "__main__":
    main()
