"""Fig. 2 of the paper, from results/*.json.  usage: python experiments/make_figures.py

(a)-(c): direct LSH candidates on the (fraction of comparisons, PC) frontier; r = 3 for RaCo-LSH.
(d):     matching F1. RaCo-LSH: random forest on the LSH candidates (every r and k of
         run_matching.py); MSMP(+): MSM on the cross-shop pairs it scores after their LSH
         (frac_scored); MSM and the forest on all cross-shop pairs as single markers.
"""
import json, os, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("RESULTS_DIR", os.path.join(HERE, "..", "results"))
OUT = os.environ.get("FIG_DIR", os.path.join(HERE, "..", "paper", "figures"))
os.makedirs(OUT, exist_ok=True)

BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.size": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "lines.linewidth": 1.3, "legend.frameon": False, "pdf.fonttype": 42,
})
STYLE = {  # name: (colour, marker, line style)
    "MSMP": (MUTED, "s", ":"), "MSMP+": (ORANGE, "^", "--"), "RaCo-LSH": (BLUE, "o", "-"),
}
XTICKS = [0.01, 0.1, 1, 10, 100]


def load(name):
    with open(os.path.join(RES, name)) as f:
        res = json.load(f)
    res.pop("_meta", None)
    return res


def frontier(res, prefix):
    """Configurations not dominated in (fraction of comparisons, pair completeness)."""
    rows = sorted((v for k, v in res.items() if k.startswith(prefix) and v["frac"] > 0),
                  key=lambda r: (r["frac"], -r["PC"]))
    out, best = [], -1.0
    for r in rows:
        if r["PC"] > best + 1e-9:
            out.append(r); best = r["PC"]
    return out


def curve(ax, name, x, y):
    color, marker, ls = STYLE[name]
    ax.plot([100 * v for v in x], y, color=color, marker=marker, linestyle=ls, label=name,
            markersize=2.4 if name == "RaCo-LSH" else 3.0, markeredgecolor="white", markeredgewidth=0.3)


def axes_style(ax, title):
    ax.set_xscale("log"); ax.set_xlim(5e-3, 150); ax.set_ylim(0, 1.0)
    ax.xaxis.set_major_locator(FixedLocator(XTICKS))
    ax.xaxis.set_major_formatter(FixedFormatter([".01", ".1", "1", "10", "100"]))
    ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.set_yticks([0, 0.5, 1.0]); ax.set_title(title, fontsize=7.5, color=INK)


def figure():
    b, m, ms = load("blocking.json"), load("matching.json"), load("msm.json")
    fig, axes = plt.subplots(2, 2, figsize=(4.8, 2.9), constrained_layout=True)
    (a1, a2), (a3, a4) = axes
    blocking = [("MSMP", frontier(b, "msmp|")), ("MSMP+", frontier(b, "msmp_plus|")),
                ("RaCo-LSH", frontier(b, "ours|r3|"))]
    for ax, key, title in ((a1, "PC", "(a) Pair completeness"), (a2, "PQ", "(b) Pair quality"),
                           (a3, "F1star", "(c) Blocking $F_1^*$")):
        for name, rows in blocking:
            curve(ax, name, [r["frac"] for r in rows], [r[key] for r in rows])
        axes_style(ax, title)
    for target in (0.8, 0.9):   # the PC targets of Table 4
        a1.axhline(target, color=MUTED, linestyle="--", linewidth=0.6, zorder=0)
    a1.legend(loc="center right", fontsize=6, handlelength=2.2)

    for name, prefix in (("MSMP", "msmp|"), ("MSMP+", "msmp_plus|")):
        rows = sorted((v for k, v in ms.items() if k.startswith(prefix) and v["frac_scored"] > 0),
                      key=lambda r: r["frac_scored"])
        curve(a4, name, [r["frac_scored"] for r in rows], [r["F1"] for r in rows])
    rf = sorted((v for k, v in m.items() if re.match(r"rf\|r\d+\|k\d+$", k)), key=lambda r: r["frac"])
    curve(a4, "RaCo-LSH", [r["frac"] for r in rf], [r["F1"] for r in rf])
    ex, msm = m["rf|exhaustive"], ms["msm|all"]
    h_ex, = a4.plot([100 * ex["frac"]], [ex["F1"]], color=BLUE, marker="D", markersize=4, linestyle="none",
                    markeredgecolor="white", markeredgewidth=0.3, label="Exhaustive RF")
    h_msm, = a4.plot([100 * msm["frac_scored"]], [msm["F1"]], color=MUTED, marker="s", markersize=4,
                     linestyle="none", markeredgecolor="white", markeredgewidth=0.3, label="MSM")
    axes_style(a4, "(d) Matching $F_1$")
    a4.legend(handles=[h_ex, h_msm], loc="upper right", bbox_to_anchor=(1.0, 0.86), fontsize=6, handlelength=1.2)

    for ax in (a3, a4):
        ax.set_xlabel("Comparisons (%)")
    fig.savefig(os.path.join(OUT, "results.pdf"))
    fig.savefig(os.path.join(OUT, "results.png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    figure()
    print("figure written to", os.path.abspath(OUT))
