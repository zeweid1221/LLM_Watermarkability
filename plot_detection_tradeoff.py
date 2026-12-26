"""Render the shared-log-axis tradeoff figure from the released aggregates."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

from reproduce_detection import DATA, RULES, read

LABELS = ("Anchor-ECC", "Binary", "CW-ABCD", "Unigram", "Grouped-KGW50", "Grouped-KGW25")


def matched_means():
    return [{k: v if k == "rule" else float(v) for k, v in row.items()}
            for row in read(DATA / "detection_qwen_tradeoff.csv")]


def plot(rows):
    output = Path(__file__).resolve().parent / "outputs/detection_figures"
    output.mkdir(parents=True, exist_ok=True)
    color, accent = "#145C7C", "#BD4A15"
    with plt.rc_context({"font.family": "serif", "font.size": 11,
                         "axes.titlesize": 12, "pdf.fonttype": 42}):
        fig, axes = plt.subplots(2, 3, figsize=(9.3, 3.45), sharex=True, sharey=True)
        fig.subplots_adjust(left=.07, right=.985, bottom=.18, top=.82,
                            wspace=.14, hspace=.58)
        # Use a shared log axis but label ticks in the original PPL units.
        axis = axes[0, 0]
        axis.set_xscale("log")
        ticks = [5, 7.5, 10, 15, 25, 35]
        axis.set_xticks(ticks, labels=[f"{x:g}" for x in ticks])
        axis.xaxis.set_minor_locator(NullLocator())
        for ax, rule, label in zip(axes.flat, RULES, LABELS):
            group = sorted((r for r in rows if r["rule"] == rule), key=lambda r: r["tau"])
            assert len(group) == 11 and group[0]["tau"] == .5 and group[-1]["tau"] == .99
            assert all(5 <= r["ppl"] <= 35 and 0 <= r["mean_observed_tokens"] <= 16
                       and 0 <= r["mean_tokens_given_correct"] <= 16 for r in group)
            xs = [r["ppl"] for r in group]
            ys = [r["mean_observed_tokens"] for r in group]
            correct = [r["mean_tokens_given_correct"] for r in group]
            ax.plot(xs, ys, color=color, lw=1.9, zorder=3)
            for i, marker in [(0, "o"), (-1, "s")]:
                ax.scatter(xs[i], ys[i], s=53, marker=marker, facecolor="white",
                           edgecolor=color, linewidth=1.4, zorder=4)
            ax.scatter(xs, correct, s=14, color=accent, edgecolor="white", linewidth=.45, zorder=5)
            ax.set(title=label, xlim=(5, 35), ylim=(0, 16), yticks=[0, 8, 16])
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color("#AAAAAA")
            ax.tick_params(length=2.5, color="#AAAAAA", pad=2)
            ax.grid(color="#E5E5E5", linewidth=.6, zorder=0)
        handles = [Line2D([], [], color=color, lw=2, label="All watermarked texts"),
                   Line2D([], [], color=accent, marker="o", ls="", label="Correct detections"),
                   Line2D([], [], color=color, marker="o", markerfacecolor="white",
                          ls="", label=r"$\tau=0.50$"),
                   Line2D([], [], color=color, marker="s", markerfacecolor="white",
                          ls="", label=r"$\tau=0.99$")]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.54, 1.01),
                   frameon=False, ncol=4, handletextpad=.35, columnspacing=1.5)
        fig.supxlabel("Base-model PPL (64-token prefixes)", y=.015, fontsize=12)
        fig.supylabel("Mean tokens read", x=.005, fontsize=12)
        for extension in ("pdf", "png"):
            fig.savefig(output / f"qwen_tradeoff_64_acl.{extension}", dpi=250)
        plt.close(fig)


if __name__ == "__main__":
    plot(matched_means())
