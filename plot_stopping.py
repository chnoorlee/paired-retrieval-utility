"""Draw savings and changes in hits for the two half-quota studies with frequent savings."""

import argparse
import json
from pathlib import Path

import numpy as np

from figures import INK, STYLE
import matplotlib.pyplot as plt
import refit_stability as stability
import stop_refits


def observations():
    """Sum counts within each draw and check the published summaries."""
    data = stability.DATA
    expected = json.loads((data / "stop_refits.json").read_text(encoding="utf8"))
    stability.check_alignment(None, stability.MODELS)
    with np.load(data / "stability.npz", allow_pickle=False) as masks, np.load(
        data / "stop_refits.npz", allow_pickle=False
    ) as signs:
        results = {
            name: stop_refits.evaluate(name, signs[name], masks[name], 400)
            for name in (*stability.ARCHIVE, "qwen2.5-3b")
        }

    def xy(panel):
        return panel[:, :, 3], panel[:, :, 2] - panel[:, :, 1]

    rows = []
    for study, models in (("adaptive", stability.ARCHIVE), ("popqa", ("qwen2.5-3b",))):
        panels = {
            key: sum(results[m][key].sum(axis=2) for m in models)
            for key in ("original", "fixed", "joint")
        }
        n = sum(len(stability.published(m)["ids"]) for m in models)
        if stop_refits.describe(panels, n) != expected[study]:
            raise ValueError(f"Counts disagree with the release for {study}")
        rows.append((xy(panels["joint"]), xy(panels["original"])))
    return rows


def plot(output):
    rows = observations()
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(4.82, 3.44), sharex="row", sharey="row")
        fig.subplots_adjust(top=.905, left=.17, right=.99, bottom=.15,
                            hspace=.35, wspace=.10)
        for j, title in enumerate(("Four classes", "Three classes")):
            axes[0, j].set_title(title, size=8.5, weight="bold", pad=6)

        labels = ("Archive\nChange in matches", "Qwen on PopQA\nChange in hits")
        for i, ((x, y), (x0, y0)) in enumerate(rows):
            axes[i, 0].set_ylabel(labels[i], labelpad=4)
            step = (100, 400)[i]
            right = max(x.max(), x0.max()) + .16 * step
            low, high = min(y.min(), y0.min()) - 3, max(y.max(), y0.max()) + 3
            for j, ax in enumerate(axes[i]):
                ax.set_xticks(np.arange(0, right, step))
                ax.set_yticks(np.arange(-60, 50, 10 if i == 0 else 20))
                ax.set_xlim(-.1 * step, right)
                ax.set_ylim(low, high)
                ax.set_axisbelow(True)
                ax.grid(axis="y", lw=.42, color="#dce2e6")
                ax.axhline(0, color=INK, lw=.75, zorder=1)
                ax.scatter(x[:, j], y[:, j], marker="o", c="#0072B2", s=5.6,
                           linewidths=0, alpha=.49, zorder=2)
                ax.scatter(x0[:, j], y0[:, j], marker="D", c="#D55E00", s=32,
                           edgecolor="white", linewidths=.85, zorder=3)
        fig.text(.58, .03, "Searches saved", ha="center")
        fig.savefig(output, format="pdf", metadata={"CreationDate": None})
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=Path("stopping.pdf"))
    plot(parser.parse_args().output)
