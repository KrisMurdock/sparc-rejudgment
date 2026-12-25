"""Render vector CoNLL figures from frozen offline analysis (no model calls).

Grouped-bar styling adapts plot-from-data's bar_grouped_hatch template:
small serif canvas, open spines, light grids, and redundant hatch encoding.
No condition is marked as a winning method. Paired contrasts are read from
metrics, never obtained by subtracting descriptive, coverage-varying means.
"""

import argparse
import json
from pathlib import Path

MODELS = (
    ("azure/gpt-6-luna-decision", "Luna"),
    ("azure/Decision-1.1", "Decision-1.1"),
    ("aliyun/decision-model", "Aliyun"),
)
BLUE, ORANGE, GREEN = "#0072B2", "#D55E00", "#009E73"


def configure_style():
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import font_manager

    # Refresh Times-compatible system fonts even when Matplotlib's cache predates them.
    for font_path in font_manager.findSystemFonts():
        if Path(font_path).stem.startswith("LiberationSerif-"):
            font_manager.fontManager.addfont(font_path)
    matplotlib.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": False,
        "hatch.linewidth": 0.5,
        "mathtext.fontset": "stix",
    })


def finish_axis(axis, grid="y"):
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(length=3, width=0.6)
    axis.grid(axis=grid, color="#e4e4e4", linewidth=0.5)
    axis.set_axisbelow(True)


def save(fig, output):
    import matplotlib.pyplot as plt

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, format="pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def reliability(report, output):
    import matplotlib.pyplot as plt

    calibration = report["glue"]["models"][MODELS[0][0]]["calibration"]
    classes = (
        ("entailment", BLUE, "o", "-"),
        ("neutral", ORANGE, "s", "--"),
        ("contradiction", GREEN, "^", ":"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.45), sharex=True, sharey=True)
    for axis, (method, title) in zip(axes, (
        ("peer_linear", "(a) Arithmetic peer pool"),
        ("probability_feedback", "(b) Luna probability feedback"),
    )):
        axis.plot([0, 1], [0, 1], color="#777777", linestyle="--", linewidth=0.8)
        for label, color, marker, style in classes:
            bins = calibration[method]["per_class_reliability_curve"][label]
            occupied = [row for row in bins if row["count"]]
            axis.plot(
                [row["mean_probability"] for row in occupied],
                [row["frequency"] for row in occupied],
                marker=marker, markersize=3.5, linestyle=style,
                linewidth=1.1, color=color, label=label.capitalize(),
            )
        axis.set(title=title, xlim=(0, 1), ylim=(0, 1),
                 xlabel="Mean predicted probability")
        axis.set_xticks([0, 0.25, 0.5, 0.75, 1])
        axis.set_yticks([0, 0.25, 0.5, 0.75, 1])
        axis.set_aspect("equal", adjustable="box")
        finish_axis(axis, "both")
    axes[0].set_ylabel("Empirical class frequency")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.subplots_adjust(bottom=0.28, left=0.08, right=0.99, top=0.88, wspace=0.22)
    save(fig, output)


def main_results(report, metrics, output):
    import matplotlib.pyplot as plt
    import numpy as np

    conditions = (
        ("baseline", "First", "#bdbdbd", ""),
        ("independent_repeat", "Repeat", "#737373", ".."),
        ("label_feedback", "Labels", "#E69F00", "--"),
        ("probability_feedback", "Probabilities", BLUE, "//"),
        ("peer_linear", "Peer pool", GREEN, "xx"),
    )
    fig, (absolute, paired) = plt.subplots(
        1, 2, figsize=(6.3, 2.8), gridspec_kw={"width_ratios": [1.45, 1]},
    )
    positions = np.arange(len(MODELS))
    width = 0.15
    for index, (key, name, color, hatch) in enumerate(conditions):
        values = [report["glue"]["models"][m]["calibration"][key]["brier"]
                  for m, _ in MODELS]
        absolute.bar(positions + (index - 2) * width, values, width=width,
                     label=name, color=color, hatch=hatch,
                     edgecolor="#333333", linewidth=0.35)
    absolute.set(ylim=(0, 0.45), ylabel="Mean multiclass Brier\n(lower is better)",
                 title="(a) Descriptive; valid directions vary")
    absolute.set_xticks(positions, [name for _, name in MODELS])
    absolute.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
    finish_axis(absolute)
    handles, labels = absolute.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False,
               handlelength=1.3, columnspacing=1.1)

    for index, (model, _) in enumerate(MODELS):
        contrasts = metrics["reviewers"][model]["comparisons"]
        fp = contrasts["probability_feedback_minus_peer_average"]
        fr = contrasts["probability_feedback_minus_independent_repeat"]
        if fp["complete_pairs"] != 548 or fr["complete_pairs"] != 548:
            raise ValueError("Unexpected matched-pair coverage; audit masks before plotting")
        delta = fp["brier_delta_complete_pairs"]
        lower, upper = fp["bootstrap_95_interval"]
        repeat_gap = delta - fr["brier_delta_complete_pairs"]
        # Frozen ledger audit confirms the F-P and F-R masks are identical.
        # A repeat interval is unavailable: do not subtract interval endpoints.
        paired.errorbar(delta, index - 0.1, xerr=[[delta - lower], [upper - delta]],
                        fmt="o", markersize=4, color=BLUE, capsize=2,
                        linewidth=1, label="F - P, 95% interval" if index == 0 else None)
        paired.plot(repeat_gap, index + 0.1, marker="D", markersize=4,
                    markerfacecolor="white", color=ORANGE, linestyle="none",
                    label="R - P, point estimate" if index == 0 else None)
    paired.axvline(0, color="#777777", linewidth=0.8)
    paired.set(xlim=(-0.075, 0.125), ylim=(2.45, -0.5),
               title="(b) Matched contrasts; 548 pairs",
               xlabel="Brier difference from peer pool")
    paired.set_xticks([-0.05, 0, 0.05, 0.10])
    paired.set_yticks(positions, [name for _, name in MODELS])
    handles, labels = paired.get_legend_handles_labels()
    order = [labels.index("F - P, 95% interval"), labels.index("R - P, point estimate")]
    fig.legend([handles[i] for i in order], [labels[i] for i in order],
               loc="lower right", bbox_to_anchor=(0.99, 0),
               frameon=False, handlelength=1.1)
    finish_axis(paired, "x")
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.31, top=0.76, wspace=0.52)
    save(fig, output)


def robustness(report, probe, output):
    import matplotlib.pyplot as plt
    import numpy as np

    luna = report["glue"]["models"][MODELS[0][0]]
    pools = (
        ("linear", "Arithmetic (frozen)"),
        ("logop", "Geometric (LogOP)"),
        ("entropy_weighted", "Entropy weighted"),
        ("vote", "Hard vote"),
        ("temperature_0.7", "Fixed $T = 0.7$"),
        ("temperature_1.3", "Fixed $T = 1.3$"),
    )
    fig = plt.figure(figsize=(6.3, 2.85))
    grid = fig.add_gridspec(2, 2, width_ratios=[1.05, 1], hspace=0.78, wspace=0.58)
    axis = fig.add_subplot(grid[:, 0])
    values = [luna["feedback_minus_peer_pool"][key]["feedback_minus_pool_brier"]
              for key, _ in pools]
    if any(luna["feedback_minus_peer_pool"][key]["complete_pairs"] != 548
           for key, _ in pools):
        raise ValueError("Unexpected pool coverage")
    bars = axis.barh(np.arange(len(pools)), values, height=0.55,
                     color=BLUE, edgecolor="#333333", linewidth=0.4)
    for bar, value in zip(bars, values):
        axis.text(value + 0.002, bar.get_y() + bar.get_height() / 2,
                  f"+{value:.3f}", va="center", fontsize=8.5)
    axis.set_yticks(np.arange(len(pools)), [label for _, label in pools])
    axis.set(xlim=(0, 0.112), ylim=(5.6, -0.6), title="(a) All no-call pools beat Luna feedback",
             xlabel="Brier(feedback) - Brier(pool)")
    axis.set_xticks([0, 0.03, 0.06, 0.09])
    finish_axis(axis, "x")

    temperatures = ["0.5", "2.0"]
    labels = ["Sharp\n$T = 0.5$", "Soft\n$T = 2.0$"]
    colors = [BLUE, ORANGE]
    shift = fig.add_subplot(grid[0, 1])
    score = fig.add_subplot(grid[1, 1])
    for index, (temperature, color, hatch) in enumerate(zip(temperatures, colors, ["//", ".."])):
        result = probe["temperatures"][temperature]
        if result["complete_pairs"] != 48 or result["valid_directions"] != 96:
            raise ValueError("Unexpected temperature-probe coverage")
        shift.bar(index, result["mean_l1"], width=0.42, color=color,
                  hatch=hatch, edgecolor="#333333", linewidth=0.4)
        shift.text(index, result["mean_l1"] + 0.006, f"{result['mean_l1']:.3f}",
                   ha="center", va="bottom", fontsize=8.5)
        delta = result["brier_delta_vs_original"]
        lower, upper = result["pair_bootstrap_95_interval"]
        score.errorbar(index, delta, yerr=[[delta - lower], [upper - delta]],
                       fmt=["o", "s"][index], color=color, markersize=4,
                       linewidth=1, capsize=3)
    shift.set(title="(b) Output shift vs historical $T = 1$", ylabel="Mean L1 shift",
              ylim=(0, 0.18), xlim=(-0.6, 1.6))
    shift.set_yticks([0, 0.08, 0.16])
    shift.set_xticks([0, 1], labels)
    score.axhline(0, color="#777777", linewidth=0.8)
    score.set(title="(c) Score change vs historical $T = 1$", ylabel="Brier difference",
              ylim=(-0.06, 0.075), xlim=(-0.6, 1.6))
    score.set_yticks([-0.04, 0, 0.04])
    score.set_xticks([0, 1], labels)
    finish_axis(shift)
    finish_axis(score)
    fig.subplots_adjust(left=0.20, right=0.99, bottom=0.14, top=0.90)
    save(fig, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", type=Path)
    parser.add_argument("output", type=Path, help="Reliability PDF; other PDFs use its directory")
    parser.add_argument("--metrics", type=Path, help="Frozen GLUE metrics for main-results PDF")
    parser.add_argument("--probe", type=Path, help="Frozen numeric intervention for robustness PDF")
    args = parser.parse_args()
    configure_style()
    report = json.loads(args.analysis.read_text())
    reliability(report, args.output)
    if args.metrics:
        main_results(
            report, json.loads(args.metrics.read_text()), args.output.with_name("main-results.pdf"),
        )
    if args.probe:
        robustness(
            report, json.loads(args.probe.read_text()), args.output.with_name("robustness.pdf"),
        )


if __name__ == "__main__":
    main()
