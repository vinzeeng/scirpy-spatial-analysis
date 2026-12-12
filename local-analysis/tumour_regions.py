import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import false_discovery_control, fisher_exact

LABELS = ["tumour_1", "tumour_2"]
COLORS = ["#007F85", "#D06427"]
PUBLISHED = ("CAEWYNQGGKLIF", "CASRASNEQFF")


def base_map(ax, points):
    ax.scatter(points.x, points.y, c="#DDE2E5", s=5, linewidths=0, rasterized=True)
    for label, color in zip(LABELS, COLORS, strict=True):
        subset = points.loc[points.cell_type.eq(label)]
        ax.scatter(subset.x, subset.y, c=color, s=12, alpha=.7, linewidths=0,
                   label=f"{label} ({len(subset)})", rasterized=True)
    ax.set(xlabel="X (µm)", ylabel="Y (µm)", aspect="equal")
    ax.invert_xaxis()
    ax.invert_yaxis()


def analyze_tumour_regions(points, raw_tcr, out, *, show_tumorpopulationen, show_tcr_paare):
    # Die Barcodes verbinden die CD8-Zellen mit den Originalsequenzen.
    spatial = points.join(raw_tcr[["alpha", "beta"]])
    has_chain = spatial[["alpha", "beta"]].notna()
    spatial["any_tcr"] = has_chain.any(axis=1)
    spatial["paired_detected"] = has_chain.all(axis=1)

    amino_acids = "[ACDEFGHIKLMNPQRSTVWY]+"
    canonical_alpha = spatial.alpha.str.fullmatch(amino_acids, na=False)
    canonical_beta = spatial.beta.str.fullmatch(amino_acids, na=False)
    spatial["canonical_pair"] = canonical_alpha & canonical_beta

    # Die Nachbarschaft kommt von den nächsten annotierten Tumorzellen.
    tumours = points.loc[points.cell_type.isin(LABELS)]
    xy = points[["x", "y"]]
    _, neighbours = cKDTree(tumours[["x", "y"]]).query(xy, k=25)
    near_tumour_2 = tumours.cell_type.to_numpy()[neighbours] == "tumour_2"
    for k in (1, 5, 15, 25):
        spatial[f"zone_{k}"] = np.where(near_tumour_2[:, :k].sum(axis=1) > k / 2, LABELS[1], LABELS[0])
    for label in LABELS:
        ref_xy = tumours.loc[tumours.cell_type.eq(label), ["x", "y"]]
        spatial[f"distance_{label}"] = cKDTree(ref_xy).query(xy)[0]

    cd8 = spatial.loc[spatial.cell_type.eq("T_CD8")]
    cd8.groupby("zone_1").agg(
        n_cd8=("x", "size"), any_tcr=("any_tcr", "sum"), beta_detected=("beta", "count"),
        paired_detected=("paired_detected", "sum"), canonical_paired=("canonical_pair", "sum"),
    ).to_csv(out / "cd8_coverage_by_neighbourhood.csv")

    paired_cd8 = cd8.loc[cd8.canonical_pair]
    result = summarize_pairs(paired_cd8, spatial)
    result.to_csv(out / "paired_cd8_clonotypes.csv", index=False)

    key = result.alpha.eq(PUBLISHED[0]) & result.beta.eq(PUBLISHED[1])
    selected = [result.loc[key].iloc[0]]
    # Größtes Paar mit mindestens zwei Dritteln nahe tumour_1 bei jeder Nachbarschaftsgröße.
    t1 = result.loc[result.n_cd8.ge(3)]
    for column in ("nearer_tumour_2", "tumour_2_majority_k5", "tumour_2_majority_k15", "tumour_2_majority_k25"):
        t1 = t1.loc[3 * t1[column] <= t1.n_cd8]
    if not t1.empty:
        selected.append(t1.iloc[0])
    examples = pd.DataFrame(selected)
    examples.to_csv(out / "examples.csv", index=False)

    beta_cohort = cd8.loc[cd8.beta.notna()]
    beta_zone = beta_cohort.zone_1.value_counts().reindex(LABELS)
    pub_beta = beta_cohort.loc[beta_cohort.beta.eq(PUBLISHED[1])]
    pub_zone = pub_beta.zone_1.value_counts().reindex(LABELS, fill_value=0)

    print(f"CD8: {len(paired_cd8)} Zellen mit kanonischem Paar, {len(result)} Profile")
    print("CD8-Zellen mit der publizierten β-Kette, unter allen mit erfasster β-Kette")
    for label in LABELS:
        print(f"  {label}: {pub_zone[label]} von {beta_zone[label]}")

    print("\nAusgewählte exakte α/β-Paare und ihre Nachbarschaften")
    columns = ["alpha", "beta", "nearer_tumour_1", "nearer_tumour_2", "q_bh_exploratory"]
    print(examples[columns].to_string(index=False))
    plot_examples(
        points, paired_cd8, examples, out,
        show_tumorpopulationen=show_tumorpopulationen, show_tcr_paare=show_tcr_paare,
    )


def summarize_pairs(paired_cd8, spatial):
    # Jedes exakte Paar mit den übrigen gepaarten CD8-Zellen vergleichen.
    all_counts = paired_cd8.zone_1.value_counts().reindex(LABELS, fill_value=0)

    pair_sizes = spatial.groupby(["alpha", "beta"]).size()
    rows = []
    for (alpha, beta), group in paired_cd8.groupby(["alpha", "beta"]):
        n_cells = len(group)
        totals = group.zone_1.value_counts().reindex(LABELS, fill_value=0)
        row = {
            "alpha": alpha,
            "beta": beta,
            "n_cd8": n_cells,
            "nearer_tumour_1": totals["tumour_1"],
            "nearer_tumour_2": totals["tumour_2"],
            "fraction_tumour_2": totals["tumour_2"] / n_cells,
        }
        for k in (5, 15, 25):
            row[f"tumour_2_majority_k{k}"] = group[f"zone_{k}"].eq(LABELS[1]).sum()
        for label in LABELS:
            row[f"median_distance_{label}"] = group[f"distance_{label}"].median()
        row["n_all_spatial_annotations"] = pair_sizes.loc[alpha, beta]
        if n_cells >= 3:
            test = fisher_exact([totals.to_list(), (all_counts - totals).to_list()])
            row["p_fisher_exploratory"] = test.pvalue
            row["odds_ratio_tumour_2"] = 1 / test.statistic if test.statistic else np.inf
        rows.append(row)
    result = pd.DataFrame(rows)
    p_values = result.p_fisher_exploratory.dropna()
    result.loc[p_values.index, "q_bh_exploratory"] = false_discovery_control(p_values)
    return result.sort_values(["n_cd8", "alpha", "beta"], ascending=[False, True, True])


def plot_examples(points, paired_cd8, examples, out, *, show_tumorpopulationen, show_tcr_paare):
    fig, ax = plt.subplots(figsize=(7.1, 6), layout="constrained")
    base_map(ax, points)
    ax.set_title("SCP2176: annotated tumour populations", loc="left", fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.11), ncol=2, frameon=False)
    fig.savefig(out / "01_tumour_populations.png", dpi=210)
    if show_tumorpopulationen:
        plt.show(block=True)
    plt.close(fig)

    panels = len(examples)
    fig, axes = plt.subplots(1, panels, figsize=(6.3 * panels, 6.05), layout="constrained", squeeze=False)
    for row, ax in zip(examples.itertuples(), axes[0], strict=True):
        base_map(ax, points)
        group = paired_cd8.loc[paired_cd8.alpha.eq(row.alpha) & paired_cd8.beta.eq(row.beta)]
        ax.scatter(group.x, group.y, s=47, c="#332552", edgecolors="white", linewidths=.6,
                   zorder=5, label=f"Exact paired CD8 profile ({len(group)})")
        nearby = f"{row.nearer_tumour_1} tumour_1, {row.nearer_tumour_2} tumour_2"
        ax.set_title(f"α {row.alpha}  /  β {row.beta}\nNearest tumour annotation: {nearby}",
                     loc="left", fontsize=10, pad=10)
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.12), ncol=3, fontsize=8, frameon=False)
    fig.suptitle("Exact paired TCR profiles in the SCP2176 tissue section", fontsize=15, fontweight="bold")
    fig.savefig(out / "02_exact_paired_tcr_examples.png", dpi=220)
    if show_tcr_paare:
        plt.show(block=True)
    plt.close(fig)
