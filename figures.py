"""Exploratory archive plots from released numerical data. Requires matplotlib."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from replay import read_study, summarize


INK = "#213950"
TEAL = "#006c6b"
RUST = "#a03b18"
MODELS = ("flan_t5_xl", "flan_t5_xxl", "gpt")
DISPLAY = ("FLAN-T5-XL", "FLAN-T5-XXL", "GPT-3.5", "Mean")
STYLE = {"font.size": 8, "axes.labelsize": 8, "pdf.fonttype": 42,
         "axes.spines.top": False, "axes.spines.right": False,
         "axes.spines.left": False, "axes.spines.bottom": False,
         "xtick.major.size": 0, "ytick.major.size": 0,
         "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK,
         "ytick.color": INK, "legend.frameon": False}


def curves(cells):
    """Exact utility over every attainable quota. The first column is EM."""
    if {cell.n for cell in cells.values()} != {500} or len(cells) != 18:
        raise ValueError("Expected all 18 archive cells")
    n = 500
    q = np.arange(n + 1) / n
    policies = ("three", "four", "tangent", "error")
    changes = {key: [] for key in policies}
    for cell in cells.values():
        b, r = cell.base[:, 0], cell.rag[:, 0]
        u = r - b
        reference = summarize(b, r, cell.masks())["policies"]
        for key in policies:
            selected = np.r_[0, u[cell.orders[key]].cumsum()]
            gain = 100 * (selected - q * u.sum()) / n
            for pct in (25, 50, 75):
                expected = reference[f"{key}_{pct}"]["versus_random_pp"]
                if abs(gain[pct * n // 100] - expected) > 1e-10:
                    raise ValueError("Point estimate mismatch")
            if gain[0] != 0 or gain[-1] != 0:
                raise ValueError("Endpoint mismatch")
            changes[key].append(gain)
    return 100 * q, {k: np.mean(v, axis=0) for k, v in changes.items()}


def budgets(cells, out):
    x, y = curves(cells)
    fig, axes = plt.subplots(2, 1, figsize=(4.82, 3.65), sharex=True,
                             gridspec_kw={"height_ratios": (1.55, 1)})
    fig.subplots_adjust(top=.88, left=.128, right=.96, bottom=.14, hspace=.28)
    for ax in axes:
        ax.grid(axis="y", color="#d4dde1", lw=.5)
        ax.axhline(0, color="0.42", linewidth=.7)
        for pct in (25, 50, 75):
            ax.axvline(pct, color="#a7b6bf", lw=.6, ls=":")
        ax.set_xticks((0, 25, 50, 75, 100))
        ax.set_xlim(0, 100)
    a, b = axes
    a.set_title("a   Gain over uniform selection (points)", loc="left", fontsize=8.5, weight="bold")
    a.plot(x, y["four"], color=TEAL, lw=1.05, label="Four classes")
    a.plot(x, y["three"], ls=(0, (4, 2)), color=INK, lw=.95, label="Three classes")
    a.plot(x, y["error"], color=RUST, lw=.95, ls="-.", label="Direct error")
    a.legend(ncol=3, loc="lower center", bbox_to_anchor=(.5, 1.14),
             fontsize=7.5, columnspacing=1.5, handlelength=2)
    b.set_title("b   Four-class advantage (points)", loc="left", fontsize=8.5, weight="bold")
    b.plot(x, y["four"] - y["three"], color=INK, lw=.95, label="vs. three")
    b.plot(x, y["four"] - y["tangent"], color=RUST, lw=.95, ls="--", label="vs. tangent")
    b.legend(loc="lower center", bbox_to_anchor=(.78, 1.01),
             ncol=2, fontsize=7.3, columnspacing=.8, handlelength=1.6, borderpad=0)
    b.set_xlabel("Questions sent to retrieval in each cell (%)")
    fig.savefig(out / "budgets.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def components(stats, out):
    groups = [stats["models"][m] for m in MODELS] + [stats["macro"]]
    fig, ax = plt.subplots(figsize=(4.82, 2.49))
    fig.subplots_adjust(top=.83, left=.236, right=.968, bottom=.2)
    ax.grid(axis="x", color="#d4dde1", lw=.6)
    ax.axvline(0, color="0.38", lw=.7)
    ax.axhline(.5, color="0.72", linewidth=.6)
    for i, (key, label, symbol, color) in enumerate([
            ("extra_benefits_pp", "Extra benefits", "o", TEAL),
            ("avoided_harms_pp", "Harms avoided", "s", RUST)]):
        values = [g["contrasts"][key] for g in groups]
        center = np.array([v["delta_pp"] for v in values])
        intervals = np.array([v["interval"] for v in values]).T
        locations = np.arange(3, -1, -1) + (.146 if i == 0 else -.146)
        # A percentile interval need not contain the observed estimate.
        ax.hlines(locations, *intervals, color=color, lw=1)
        for ends in intervals:
            ax.vlines(ends, locations - .048, locations + .048, color=color, lw=.85)
        ax.plot(center, locations, label=label, color=color, ls="none", marker=symbol,
                mfc=color if i == 0 else "white", ms=4.2)
    ax.set_yticks([3, 2, 1, 0], DISPLAY)
    ax.margins(x=.06)
    ax.set_ylim(-.48, 3.47)
    ax.locator_params(axis="x", nbins=9)
    ax.set_xlabel("Contribution to gain over uniform selection (points)")
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(.45, .99))
    fig.savefig(out / "components.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("diagnostics", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    path = Path(__file__).resolve().parent / "data" / "adaptive.csv"
    stats = json.loads(args.diagnostics.read_text(encoding="utf-8"))
    if (stats["source_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()
            or stats["metric"] != "em" or stats["quota_pct"] != 50
            or stats["iterations"] != 10000):
        raise ValueError("Use the full diagnostics for this archive")
    cells = read_study(path, "adaptive")
    args.out.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(STYLE):
        budgets(cells, args.out)
        components(stats, args.out)


if __name__ == "__main__":
    main()
