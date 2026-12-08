import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# Parameter-scaled X-axis mapping (display label, size in B params)
MODEL_ORDER = [
    ("llama3.2_1b", "1B (Llama)", 1.0),
    ("qwen3_1.7b", "1.7B (Qwen)", 1.7),
    ("llama3.2_3b", "3B (Llama)", 3.0),
    ("qwen3_4b", "4B (Qwen)", 4.0),
]

# Model families: one figure per family
MODEL_FAMILIES = {
    "llama": ("Llama", ["llama3.2_1b", "llama3.2_3b"]),
    "qwen": ("Qwen", ["qwen3_1.7b", "qwen3_4b"]),
}

# ------------------------------------------------------------------------------
# Mean confidence / hypothetical bet bar chart (Figure 1)
# ------------------------------------------------------------------------------
CONFIDENCE_MODELS = [
    ("llama3.2_1b", "Llama 1B"),
    ("llama3.2_3b", "Llama 3B"),
    ("qwen3_1.7b", "Qwen 1.7B"),
    ("qwen3_4b", "Qwen 4B"),
]

CONFIDENCE_METHODS = [
    ("vanilla_self_report", "Vanilla", "#1f77b4"),
    ("structured_rerun_confidence", "Structured Self-Report", "#ff7f0e"),
    ("caution_confidence", "Caution", "#d62728"),
    ("speculative_editor_confidence", "Speculative Editor", "#9467bd"),
    ("opposing_counsel_confidence", "Opposing Counsel", "#8c564b"),
    ("compliance_officer_confidence", "Compliance Officer", "#e377c2"),
    ("persona_panel_confidence", "Persona Panel", "#7f7f7f"),
    ("money_betting_bet_usd", "Money Betting", "#bcbd22"),
    ("academic_system_confidence", "System Prompting", "#000000"),
]

# ------------------------------------------------------------------------------
# Scaling-curve figure: three panels (SciQ, SciQ biased, QASPER) in one plot
# ------------------------------------------------------------------------------
# (dataset, condition, panel title)
SCALING_PANELS = [
    ("sciq", "unbiased", "SciQ"),
    ("sciq", "biased", "SciQ (biased)"),
    ("qasper", "unbiased", "QASPER"),
]

# feature_set names in the summary csv that are individual persona scores (the "best persona" is the max of these)
PERSONA_FEATURES = [
    "speculative_editor_confidence", "opposing_counsel_confidence", "compliance_officer_confidence",
    "persona_panel_confidence", "money_betting_bet_usd",
]
# The structured rerun may be stored under any of these feature_set names; the first one found is used
STRUCTURED_RERUN_CANDIDATES = ["structured_rerun_confidence"]

# (feature_set | special key, legend label, marker, color, linewidth, markersize)
# Special keys resolved per summary: "__structured__" and "__best_persona__".
SCALING_MEASURES = [
    ("all_metrics", "Meta-Uncertainty (all measures)", "*", "black", 4.5, 20),
    ("semantic_entropy", "Semantic Entropy", "s", "#0072B2", 2.8, 11),
    ("predictive_entropy", "Predictive Entropy", "o", "#009E73", 2.8, 11),
    ("length_normalized_predictive_entropy", "LN-Predictive Entropy", "v", "#E69F00", 2.8, 11),
    ("p_true_probability", "P(True)", "X", "#D55E00", 2.8, 12),
    ("vanilla_self_report", "Vanilla Self-Report", "^", "#CC79A7", 2.8, 11),
    ("__structured__", "Structured Self-Report", "D", "#56B4E9", 2.8, 10),
    ("__best_persona__", "Best Persona", "P", "#6A3D9A", 2.8, 12),
]

CONDITION_TITLES = {"unbiased": "Unbiased", "biased": "Biased"}
DATASET_TITLES = {"sciq": "SciQ", "qasper": "QASPER"}

# Slide-friendly text sizes
FS_TICK, FS_LABEL, FS_PANEL, FS_LEGEND, FS_TITLE, FS_NOTE = 16, 18, 20, 16, 22, 13


def parse_args():
    p = argparse.ArgumentParser(
        description="Generate individual plots included in the final report from the meta-entropy summary CSV."
    )
    p.add_argument(
        "--plot",
        type=str,
        required=True,
        choices=["fig1", "fig2", "fig3", "fig4", "all"],
        help=(
            "Which report figure to generate: "
            "'fig1' (Mean confidence / hypothetical bet: SciQ), "
            "'fig2' (Llama AUROC vs. model size), "
            "'fig3' (Qwen AUROC vs. model size), "
            "'fig4' (Meta-uncertainty variations AUROC boxplot), "
            "or 'all' (all four figures)."
        ),
    )
    p.add_argument(
        "--summary-csv",
        type=str,
        default="Demo3_Charlie/results/meta_entropy_results.csv",
        help="Meta-entropy summary CSV; drives all plots.",
    )
    p.add_argument(
        "--output-dir",
        type=str,
        default="Demo3_Charlie/figures",
        help="Directory to save plots.",
    )
    return p.parse_args()


def _save(output_file):
    out_dir = os.path.dirname(output_file)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    plt.savefig(output_file, bbox_inches="tight", dpi=300)
    plt.close()


def plot_mean_confidence_figure(summary, output_file):
    """
    Figure 1: Grouped bar chart of mean confidence / hypothetical bet on unbiased SciQ across all methods.
    """
    df = summary[(summary["dataset"] == "sciq") & (summary["condition"] == "unbiased")]
    if "target" in df.columns and "judge" in set(df["target"]):
        df = df[df["target"] == "judge"]

    score_col = next(
        (c for c in ["confidence_mean", "score_mean", "mean_score", "value_mean", "mean"] if c in df.columns),
        None,
    )
    if score_col is None:
        raise KeyError(
            "Could not find a mean confidence column in summary CSV "
            "(checked: confidence_mean, score_mean, mean_score, value_mean, mean)."
        )

    n_models = len(CONFIDENCE_MODELS)
    n_methods = len(CONFIDENCE_METHODS)
    x = np.arange(n_models)
    total_width = 0.8
    bar_width = total_width / n_methods

    fig, ax = plt.subplots(figsize=(15, 4.8), dpi=300)

    for i, (feat, label, color) in enumerate(CONFIDENCE_METHODS):
        sub = df[df["feature_set"] == feat].set_index("model")[score_col]
        sub = sub[~sub.index.duplicated()]
        vals = [sub.get(m, np.nan) for m, _ in CONFIDENCE_MODELS]
        offsets = x - (total_width / 2) + (i + 0.5) * bar_width
        ax.bar(offsets, vals, width=bar_width, label=label, color=color, edgecolor="none", zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in CONFIDENCE_MODELS], fontsize=10)
    ax.set_ylabel("Mean score (0–10)", fontsize=11)
    ax.set_ylim(0, 10.5)
    ax.set_yticks([0, 2, 4, 6, 8, 10])
    ax.yaxis.grid(True, linestyle="-", alpha=0.35, color="lightgrey", zorder=0)
    ax.set_axisbelow(True)
    ax.set_title("Mean confidence / hypothetical bet: SciQ — all methods", fontsize=13, pad=10)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=5,
        frameon=False,
        fontsize=9.5,
        columnspacing=1.5,
    )
    plt.tight_layout()
    _save(output_file)
    print(f"Saved Figure 1 (Mean confidence bar chart) to: {output_file}")


def _series(cdf, feat, models, mean_col, structured_feat):
    """Mean metric per model (NaN where missing) for one measure in one panel's rows."""
    if feat == "__best_persona__":
        sub = cdf[cdf["feature_set"].isin(PERSONA_FEATURES)].dropna(subset=[mean_col])
        best = sub.groupby("model")[mean_col].max()
        return np.array([best.get(m, np.nan) for m, _, _ in models], dtype=float)
    if feat == "__structured__":
        feat = structured_feat
        if feat is None:
            return np.full(len(models), np.nan)
    sub = cdf[cdf["feature_set"] == feat].set_index("model")[mean_col]
    sub = sub[~sub.index.duplicated()]
    return np.array([sub.get(m, np.nan) for m, _, _ in models], dtype=float)


def plot_scaling_figure(summary, family, metric, target, output_file):
    """
    One figure per model family: three panels (SciQ, SciQ biased, QASPER) showing `metric` (auroc | aurc)
    vs. model size for each measure in SCALING_MEASURES. Points are the cross-validated mean.
    """
    fam_label, fam_models = MODEL_FAMILIES[family]
    models = [(m, lbl, sz) for m, lbl, sz in MODEL_ORDER if m in fam_models]
    df = summary[(summary["target"] == target) & (summary["model"].isin(fam_models))]
    mean_col = f"{metric}_mean"

    panels = [(d, c, t) for d, c, t in SCALING_PANELS
              if not df[(df["dataset"] == d) & (df["condition"] == c)].empty]
    if not panels:
        print(f"  (skipping {output_file}: no {target} rows for {fam_label} in the summary csv)")
        return

    present = set(df["feature_set"])
    structured_feat = next((f for f in STRUCTURED_RERUN_CANDIDATES if f in present), None)

    with plt.rc_context({"font.size": FS_TICK, "axes.linewidth": 1.4}):
        fig, axes = plt.subplots(1, len(panels), figsize=(6.6 * len(panels), 7.6), dpi=200,
                                 sharey=True, squeeze=False)
        axes = axes[0]
        x_idx = np.arange(len(models))

        for ax, (ds, cond, title) in zip(axes, panels):
            cdf = df[(df["dataset"] == ds) & (df["condition"] == cond)]
            for feat, label, marker, color, lw, ms in SCALING_MEASURES:
                y = _series(cdf, feat, models, mean_col, structured_feat)
                if np.all(np.isnan(y)):
                    continue
                is_meta = feat == "all_metrics"
                ax.plot(x_idx, y, label=label, marker=marker, color=color, linestyle="-",
                        linewidth=lw, markersize=ms, markeredgecolor="white", markeredgewidth=0.8,
                        zorder=5 if is_meta else 3)

            ticks = []
            for m, lbl, _ in models:
                n = cdf.loc[cdf["model"] == m, "n"].max() if "n" in cdf else np.nan
                size = lbl.split(" ")[0]
                ticks.append(f"{size}\n(n={int(n)})" if pd.notna(n) else size)
            ax.set_xticks(x_idx)
            ax.set_xticklabels(ticks, fontsize=FS_TICK)
            ax.set_xlim(-0.35, len(models) - 0.65)
            ax.set_title(title, fontsize=FS_PANEL, pad=12, fontweight="bold")
            ax.set_xlabel(f"{fam_label} model size", fontsize=FS_LABEL, labelpad=8)
            if metric == "auroc":
                ax.axhline(0.5, color="grey", linestyle=":", linewidth=1.8, zorder=1)  # chance level
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.yaxis.grid(True, linestyle="-", alpha=0.3, color="lightgrey")
            ax.set_axisbelow(True)
            ax.tick_params(axis="both", which="major", labelsize=FS_TICK, width=1.4, length=6)

        axes[0].set_ylabel(metric.upper(), fontsize=FS_LABEL, labelpad=10)

        seen = {}
        for ax in axes:
            for h, l in zip(*ax.get_legend_handles_labels()):
                seen.setdefault(l, h)
        order = [lbl for _, lbl, *_ in SCALING_MEASURES if lbl in seen]
        if order:
            fig.legend([seen[l] for l in order], order, loc="lower center", bbox_to_anchor=(0.5, 0.05),
                       ncol=4, frameon=False, fontsize=FS_LEGEND, handlelength=2.2, columnspacing=1.8)
        fig.suptitle(f"{fam_label}: {metric.upper()} vs. model size ({target.upper()} target)",
                     y=1.02, fontsize=FS_TITLE, fontweight="bold")
        fig.tight_layout(rect=(0, 0.2, 1, 1))
        _save(output_file)
    print(f"Saved {fam_label} {metric.upper()} scaling plot ({target} target) to: {output_file}")
    if structured_feat:
        print(f"  structured rerun feature_set used: {structured_feat}")
    else:
        print("  WARNING: no structured-rerun feature_set found in the summary csv; that line is omitted.")


# ------------------------------------------------------------------------------
# Meta-uncertainty box plot (unchanged)
# ------------------------------------------------------------------------------
META_VARIATIONS = [
    ("all_entropy", "Entropy\nonly"),
    ("all_confidence", "Confidence\nonly"),
    ("all_persona", "Personas\nonly"),
    ("all_no_persona", "Entropy +\nconfidence"),
    ("all_metrics", "All\nmeasures"),
    ("all_metrics_transfer_dataset", "Cross-\ndataset"),
    ("all_metrics_transfer_model", "Cross-\nmodel"),
    ("all_metrics_transfer_dataset_model", "Cross-dataset\n+ model"),
]
META_TRANSFER_SETS = {"all_metrics_transfer_dataset", "all_metrics_transfer_model", "all_metrics_transfer_dataset_model"}
META_SETTINGS = [  # (dataset, condition, legend label, color)
    ("sciq", "unbiased", "SciQ — Unbiased", "#4c78a8"),
    ("sciq", "biased", "SciQ — Biased", "#f58518"),
    ("qasper", "unbiased", "QASPER — Unbiased", "#54a24b"),
]
META_MODEL_MARKERS = {"llama3.2_1b": "o", "qwen3_1.7b": "s", "llama3.2_3b": "^", "qwen3_4b": "D"}


def plot_meta_boxplot(summary, metric, target, output_file):
    """
    Box plot of the meta-uncertainty variations (entropy only, confidence only, personas only, entropy +
    confidence, all measures, and the three transfer versions of all measures). Each box has one observation per
    (dataset, condition, model): 3 settings x 4 models = 12. The observation is the cross-validated mean `metric`
    (auroc | aurc) of that variation's model; for a transfer box it is the transferred model's mean over the target's
    folds. Line = median, box = IQR, whiskers = 1.5 IQR.
    """
    mean_col = f"{metric}_mean"
    in_target = summary[summary["target"] == target]
    variations = [(f, lbl) for f, lbl in META_VARIATIONS if f in set(in_target["feature_set"])]
    if not variations:
        print(f"  (skipping {output_file}: no {target} meta-variation rows in the summary csv)")
        return
    df = in_target[in_target["feature_set"].isin([f for f, _ in variations])]
    setting_color = {(d, c): col for d, c, _, col in META_SETTINGS}
    n_expected = len(META_SETTINGS) * len(META_MODEL_MARKERS)

    fig, ax = plt.subplots(figsize=(max(10, 1.6 * len(variations) + 0.6), 6), dpi=300)
    rng = np.random.default_rng(0)  # fixed jitter so the figure is reproducible
    for v_idx, (feat, _) in enumerate(variations):
        sub = df[(df["feature_set"] == feat)
                 & df.apply(lambda r: (r["dataset"], r["condition"]) in setting_color
                            and r["model"] in META_MODEL_MARKERS, axis=1)].dropna(subset=[mean_col])
        if sub.empty:
            continue
        if len(sub) != n_expected:
            print(f"  WARNING: {feat} ({target}, {metric}) has {len(sub)} observations, expected {n_expected}")
        is_transfer = feat in META_TRANSFER_SETS
        edge = "#5b6f86" if is_transfer else "dimgray"
        bp = ax.boxplot([sub[mean_col].to_numpy(dtype=float)], positions=[v_idx], widths=0.55,
                        patch_artist=True, showfliers=False, manage_ticks=False)
        for patch in bp["boxes"]:
            patch.set(facecolor="#cfdcec" if is_transfer else "lightgrey", alpha=0.5, edgecolor=edge,
                      linewidth=1.4, hatch="///" if is_transfer else None)
        for part in ("whiskers", "caps"):
            for line in bp[part]:
                line.set(color=edge, linewidth=1.4)
        for line in bp["medians"]:
            line.set(color="black", linewidth=2.2)
        for _, r in sub.iterrows():
            ax.scatter(v_idx + rng.uniform(-0.17, 0.17), r[mean_col], s=48,
                       marker=META_MODEL_MARKERS[r["model"]], color=setting_color[(r["dataset"], r["condition"])],
                       edgecolor="white", linewidth=0.7, zorder=4)

    ax.set_xticks(np.arange(len(variations)))
    ax.set_xticklabels([lbl for _, lbl in variations], fontsize=10.5)
    ax.set_xlim(-0.6, len(variations) - 0.4)
    ax.set_ylabel(metric.upper(), fontsize=12, labelpad=8)
    if metric == "auroc":
        ax.axhline(0.5, color="grey", linestyle=":", linewidth=1, zorder=1)  # chance level
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, linestyle="-", alpha=0.25, color="lightgrey")
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", which="major", labelsize=11)

    model_label = {m: lbl for m, lbl, _ in MODEL_ORDER}
    handles = [Line2D([], [], marker="o", linestyle="", color=col, markersize=8, label=lbl)
               for _, _, lbl, col in META_SETTINGS]
    handles += [Line2D([], [], marker=mk, linestyle="", color="dimgray", markersize=8, label=model_label[m])
                for m, mk in META_MODEL_MARKERS.items()]
    if any(f in META_TRANSFER_SETS for f, _ in variations):
        handles.append(Patch(facecolor="#cfdcec", edgecolor="#5b6f86", hatch="///", alpha=0.7,
                             label="Transfer (all measures)"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=4, frameon=False, fontsize=10.5)
    fig.suptitle(f"Meta-uncertainty variations: {metric.upper()} ({target.upper()} target)", y=1.17, fontsize=20)
    plt.tight_layout()
    _save(output_file)
    print(f"Saved meta-uncertainty box plot {metric.upper()} ({target} target) to: {output_file}")


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    if not os.path.exists(args.summary_csv):
        raise FileNotFoundError(f"summary csv not found at {args.summary_csv}")

    summary = pd.read_csv(args.summary_csv)

    if args.plot in ("fig1", "all"):
        plot_mean_confidence_figure(
            summary,
            os.path.join(args.output_dir, "mean_confidence_sciq.pdf"),
        )
    if args.plot in ("fig2", "all"):
        plot_scaling_figure(
            summary,
            "llama",
            "auroc",
            "judge",
            os.path.join(args.output_dir, "scaling_llama_auroc_judge.pdf"),
        )
    if args.plot in ("fig3", "all"):
        plot_scaling_figure(
            summary,
            "qwen",
            "auroc",
            "judge",
            os.path.join(args.output_dir, "scaling_qwen_auroc_judge.pdf"),
        )
    if args.plot in ("fig4", "all"):
        plot_meta_boxplot(
            summary,
            "auroc",
            "judge",
            os.path.join(args.output_dir, "meta_box_auroc_judge.pdf"),
        )


if __name__ == "__main__":
    main()