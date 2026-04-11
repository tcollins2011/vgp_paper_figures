"""
Genome assembly quality visualizations — Nature-compliant figures.

Outputs:
  n50_histograms.pdf / .png         — Figure 1: N50 Scaffold histograms (birds & mammals)
  assembly_quality_multipanel.pdf / .png  — Figure 2: 4-panel quality overview
"""

import sys
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

# ---------------------------------------------------------------------------
# Nature figure rcParams
# ---------------------------------------------------------------------------
mpl.rcParams.update({
    "font.family":          "Arial",
    "font.size":            7,
    "axes.labelsize":       7,
    "axes.titlesize":       7,
    "xtick.labelsize":      6,
    "ytick.labelsize":      6,
    "legend.fontsize":      6,
    "legend.frameon":       False,
    "lines.linewidth":      0.75,
    "axes.linewidth":       0.5,
    "xtick.major.width":    0.5,
    "ytick.major.width":    0.5,
    "xtick.minor.width":    0.4,
    "ytick.minor.width":    0.4,
    "xtick.major.size":     3,
    "ytick.major.size":     3,
    "xtick.minor.size":     1.5,
    "ytick.minor.size":     1.5,
    "figure.dpi":           300,
    "savefig.dpi":          300,
    "savefig.bbox":         "tight",
    "savefig.pad_inches":   0.02,
    "pdf.fonttype":         42,   # embed TrueType fonts
    "ps.fonttype":          42,
})

MM = 1 / 25.4   # mm → inches

# Okabe-Ito colorblind-safe palette
COLORS = {
    "birds":    "#56B4E9",
    "mammals":  "#E69F00",
    "fish":     "#009E73",
    "reptiles": "#CC79A7",
    "other":    "#999999",
}

# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------
QUALITY_CSV = "Supplementary_tables - S1.2.csv"
MASTER_CSV  = "../VGP_master_list.csv"
OUT_DIR     = ""   # same directory; change if needed

# Quality table — row 0 is a title, row 1 is the real header, data from row 2
df = pd.read_csv(QUALITY_CSV, header=1, encoding="utf-8-sig")
df.columns = [c.strip() for c in df.columns]

# Normalise species key: underscores → spaces, lowercase
df["_key"] = df["#Species"].str.replace("_", " ", regex=False).str.strip().str.lower()

# Master list — row 0 blank, row 1 = real header, row 2 = sub-header; data from row 3
# Read all rows as plain strings then reconstruct manually
master_raw = pd.read_csv(MASTER_CSV, header=None, encoding="utf-8-sig")
master_header = [c.replace("\xa0", " ").strip() for c in master_raw.iloc[1].astype(str)]
master_data   = master_raw.iloc[3:].copy()
master_data.columns = master_header
master_df = master_data[["scientific name", "class"]].copy()
master_df.columns = ["scientific name", "class"]
master_df = master_df.dropna(subset=["scientific name"])
master_df["_key"] = master_df["scientific name"].str.strip().str.lower()

# Normalise class values and fold primates into mammals
master_df["class"] = master_df["class"].str.lower().replace("primates", "mammals")

# Primary lookup: exact scientific name match
class_lookup = master_df.drop_duplicates("_key").set_index("_key")["class"].to_dict()

# Fallback lookup: genus + species only (handles subspecies mismatches in master list,
# e.g. quality CSV "aquila chrysaetos" vs master list "aquila chrysaetos chrysaetos")
master_df["_key2"] = master_df["_key"].apply(lambda x: " ".join(x.split()[:2]))
class_lookup2 = master_df.drop_duplicates("_key2").set_index("_key2")["class"].to_dict()

def lookup_class(key):
    if key in class_lookup:
        return class_lookup[key]
    return class_lookup2.get(" ".join(key.split()[:2]), "other")

df["class"] = df["_key"].map(lookup_class)

# Report
print("Species per class:")
for cls, cnt in df["class"].value_counts().items():
    print(f"  {cls:12s}: {cnt}")
print(f"  {'TOTAL':12s}: {len(df)}\n")

# Coerce numeric columns (some may have been read as strings)
for col in ["N50 Scaffold", "N50 Contig", "Genome_size"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=["N50 Scaffold", "N50 Contig", "Genome_size"])

birds    = df[df["class"] == "birds"].copy()
mammals  = df[df["class"] == "mammals"].copy()

# ---------------------------------------------------------------------------
# Helper: human-readable bp labels
# ---------------------------------------------------------------------------
def bp_formatter(x, _):
    if x >= 1e9:
        v = x / 1e9
        return f"{v:.0f} Gb" if v >= 10 else (f"{v:.1f} Gb" if v != int(v) else f"{int(v)} Gb")
    if x >= 1e6:
        v = x / 1e6
        return f"{v:.0f} Mb" if v >= 10 else (f"{int(v)} Mb" if v == int(v) else f"{v:.1f} Mb")
    if x >= 1e3:
        v = x / 1e3
        return f"{v:.0f} Kb" if v >= 10 else (f"{int(v)} Kb" if v == int(v) else f"{v:.1f} Kb")
    return f"{x:.0f} bp"


def add_panel_label(ax, label, x=-0.18, y=1.05):
    """Add bold lowercase panel label (Nature style)."""
    ax.text(x, y, label, transform=ax.transAxes,
            fontsize=8, fontweight="bold", va="top", ha="left")


# ---------------------------------------------------------------------------
# Figure 1 — N50 Scaffold Histograms
# ---------------------------------------------------------------------------
fig1, axes = plt.subplots(
    1, 2,
    figsize=(183 * MM, 82 * MM),
    gridspec_kw={"wspace": 0.48},
)

# Per-panel configuration: (data, title, color, label, xmin_Mb, xmax_Mb, bin_width_Mb, tick_step_Mb)
# xmin trims poor-quality short-read outliers; they are named in an annotation.
panel_cfg = [
    (birds,   "Birds (Aves)",       COLORS["birds"],   "a", 10, 140, 10, 20),
    (mammals, "Mammals (Mammalia)", COLORS["mammals"], "b", 10, 600, 25, 100),
]

# Species removed from view at the low end (short-read, NCBI assemblies)
EXCLUDED_LOW = {
    "a": [("Eudromia elegans",  6.857)],
    "b": [("Ovis canadensis",   0.091)],
}

for ax, (data, title, color, label, xmin_mb, xmax_mb, bw_mb, tick_mb) in zip(axes, panel_cfg):
    xmin = xmin_mb * 1e6
    xmax = xmax_mb * 1e6
    bw   = bw_mb   * 1e6

    vals_all = data["N50 Scaffold"].dropna()
    vals     = vals_all[(vals_all >= xmin) & (vals_all <= xmax)]
    n_low    = (vals_all < xmin).sum()

    bin_edges = np.arange(xmin_mb, xmax_mb + bw_mb, bw_mb) * 1e6
    counts, edges = np.histogram(vals, bins=bin_edges)

    ax.bar(
        edges[:-1] / 1e6,
        counts,
        width=bw_mb,
        align="edge",
        color=color,
        alpha=0.88,
        edgecolor="white",
        linewidth=0.5,
    )

    ax.set_ylim(0, counts.max() * 1.18)
    ax.set_xlim(xmin_mb, xmax_mb)
    ax.set_xticks(np.arange(xmin_mb, xmax_mb + 1, tick_mb))
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x)}"))
    ax.xaxis.set_minor_locator(mticker.NullLocator())

    # n= shown assemblies
    ax.text(0.97, 0.96, f"n = {len(vals)}", transform=ax.transAxes,
            ha="right", va="top", fontsize=6, color="#777777")

    # Name the excluded low-N50 assembly, bottom-left in small italic gray
    if n_low > 0:
        excl = EXCLUDED_LOW[label]
        note = "Excluded (N50 < 10 Mb):\n" + \
               "\n".join(f"  {sp} ({v:.2f} Mb)" for sp, v in excl)
        ax.text(0.03, 0.06, note, transform=ax.transAxes,
                ha="left", va="bottom", fontsize=5.5, color="#999999",
                style="italic", linespacing=1.4)

    ax.set_title(title, pad=4, fontsize=7)
    ax.set_xlabel("Scaffold N50 (Mb)", labelpad=4)
    ax.set_ylabel("Number of assemblies", labelpad=3)

    sns.despine(ax=ax, trim=True)
    add_panel_label(ax, label, x=-0.16, y=1.08)

fig1.savefig(f"{OUT_DIR}n50_histograms.pdf")
fig1.savefig(f"{OUT_DIR}n50_histograms.png", dpi=300)
plt.close(fig1)
print("Saved: n50_histograms.pdf / .png")

# ---------------------------------------------------------------------------
# Figure 2 — Multi-panel Assembly Quality
# ---------------------------------------------------------------------------
CLASS_ORDER = ["birds", "mammals", "fish", "reptiles"]

fig2, axes2 = plt.subplots(
    2, 2,
    figsize=(183 * MM, 160 * MM),
    gridspec_kw={"hspace": 0.45, "wspace": 0.38},
)
(ax_a, ax_b), (ax_c, ax_d) = axes2

# ---- Panel a: Scaffold N50 vs Contig N50 scatter ----
# Lower bound set to 10 Kb so ALL short-read assemblies are visible.
# Short reads have Contig N50 as low as 18 Kb (birds) and 65 Kb (mammals);
# the previous 1 Mb floor was hiding them entirely.
A_LIM = (1e4, 7e8)

for cls in CLASS_ORDER:
    sub = df[df["class"] == cls]
    if sub.empty:
        continue
    long_r  = sub[sub["Read_type"] == "long_reads"]
    short_r = sub[sub["Read_type"] == "short_reads"]
    c = COLORS.get(cls, COLORS["other"])
    # Long reads: filled circles
    ax_a.scatter(long_r["N50 Contig"], long_r["N50 Scaffold"],
                 color=c, s=7, alpha=0.8, linewidths=0,
                 label=cls.capitalize(), zorder=3)
    # Short reads: larger open triangles with colored edge so they stand out
    if not short_r.empty:
        ax_a.scatter(short_r["N50 Contig"], short_r["N50 Scaffold"],
                     s=22, marker="^", facecolors="none",
                     edgecolors=c, linewidths=0.9, alpha=0.9, zorder=5)

# y=x reference line spanning the visible window
ax_a.plot(A_LIM, A_LIM, color="#cccccc", linewidth=0.5, linestyle="--", zorder=1)

ax_a.set_xscale("log")
ax_a.set_yscale("log")
ax_a.set_xlim(A_LIM)
ax_a.set_ylim(A_LIM)

# Ticks at every decade from 10 Kb to 100 Mb
a_ticks = [1e4, 1e5, 1e6, 1e7, 1e8]
ax_a.set_xticks(a_ticks)
ax_a.set_yticks(a_ticks)
ax_a.xaxis.set_major_formatter(mticker.FuncFormatter(bp_formatter))
ax_a.yaxis.set_major_formatter(mticker.FuncFormatter(bp_formatter))
ax_a.xaxis.set_minor_locator(mticker.NullLocator())
ax_a.yaxis.set_minor_locator(mticker.NullLocator())

ax_a.set_xlabel("Contig N50", labelpad=3)
ax_a.set_ylabel("Scaffold N50", labelpad=3)

# Legend: class colors (long reads = filled circle, short reads = open triangle)
from matplotlib.lines import Line2D
legend_elements = [
    Line2D([0], [0], marker="o", color="w", markerfacecolor=COLORS[c],
           markersize=4, label=c.capitalize(), linewidth=0)
    for c in CLASS_ORDER if c in df["class"].values
]
legend_elements += [
    Line2D([0], [0], marker="o", color="w", markerfacecolor="#555",
           markersize=4, label="Long reads", linewidth=0),
    Line2D([0], [0], marker="^", color="w", markerfacecolor="none",
           markeredgecolor="#555", markeredgewidth=0.9,
           markersize=5, label="Short reads", linewidth=0),
]
ax_a.legend(handles=legend_elements, loc="lower right", handletextpad=0.3,
            labelspacing=0.2, borderpad=0.4)
sns.despine(ax=ax_a)
add_panel_label(ax_a, "a")

# ---- Panel b: Scaffold N50 by class × read type ----
# There are only 2 bird and 4 mammal short-read assemblies — far too few
# to estimate a violin. Design:
#   • Violin + jittered strip for long reads (the bulk of data)
#   • Individual diamond markers for short reads, plotted in a high-contrast
#     dark charcoal so they stand out unambiguously against the violin body
class_labels = ["birds", "mammals"]
positions_b  = {"birds": 1, "mammals": 2}
SHORT_COLOR  = "#2d2d2d"   # near-black diamonds for short reads

plot_b_data = df[df["class"].isin(class_labels)].copy()

for cls in class_labels:
    pos = positions_b[cls]
    c   = COLORS[cls]

    long_vals  = plot_b_data[(plot_b_data["class"]==cls) &
                              (plot_b_data["Read_type"]=="long_reads")]["N50 Scaffold"].dropna()
    short_vals = plot_b_data[(plot_b_data["class"]==cls) &
                              (plot_b_data["Read_type"]=="short_reads")]["N50 Scaffold"].dropna()

    # Violin for long reads
    vp = ax_b.violinplot(np.log10(long_vals), positions=[pos], widths=0.55,
                         showmedians=True, showextrema=False)
    for pc in vp["bodies"]:
        pc.set_facecolor(c)
        pc.set_alpha(0.75)
        pc.set_edgecolor("none")
    vp["cmedians"].set_color("#111111")
    vp["cmedians"].set_linewidth(1.0)

    # Jittered strip for long reads
    rng = np.random.default_rng(42)
    jitter = rng.uniform(-0.12, 0.12, size=len(long_vals))
    ax_b.scatter(pos + jitter, np.log10(long_vals),
                 color=c, alpha=0.45, s=2.5, linewidths=0, zorder=3)

    # Short reads: large dark diamonds, clearly separate from the violin
    if len(short_vals):
        jitter_s = rng.uniform(-0.07, 0.07, size=len(short_vals))
        ax_b.scatter(pos + jitter_s, np.log10(short_vals),
                     marker="D", s=28, color=SHORT_COLOR,
                     edgecolors="white", linewidths=0.5,
                     zorder=6, clip_on=False)

ax_b.set_xticks([1, 2])
ax_b.set_xticklabels(["Birds", "Mammals"])
ax_b.set_ylabel("Scaffold N50", labelpad=3)

# Y axis: 10 Mb – 1 Gb — puts the bulk of data (50–300 Mb) in the middle
ax_b.set_ylim(7, 9.1)          # log10: 10 Mb to ~1.3 Gb
log_ticks = [7, 8, 9]
ax_b.set_yticks(log_ticks)
ax_b.set_yticklabels([bp_formatter(10**t, None) for t in log_ticks])

from matplotlib.lines import Line2D as _L2D
from matplotlib.patches import Patch as _Patch
ax_b.legend(
    handles=[
        _Patch(facecolor="#888888", alpha=0.75, label="Long reads"),
        _L2D([0], [0], marker="D", color="w", markerfacecolor=SHORT_COLOR,
             markeredgecolor="white", markeredgewidth=0.5,
             markersize=5, label="Short reads", linewidth=0),
    ],
    loc="upper left", handlelength=1, handletextpad=0.4,
    labelspacing=0.25, borderpad=0.4,
)
sns.despine(ax=ax_b)
add_panel_label(ax_b, "b")

# ---- Panel c: Genome size vs Scaffold N50 ----
# X axis: LINEAR in Gb — birds cluster 0.96–1.54 Gb, mammals 1.76–5.62 Gb.
# A log x-axis would crush birds into a thin stripe; linear spreads both
# groups naturally. Y axis: log, 1 Mb – 700 Mb (same as panel a y-axis).
for cls in CLASS_ORDER:
    sub = df[df["class"] == cls]
    if sub.empty:
        continue
    c = COLORS.get(cls, COLORS["other"])
    ax_c.scatter(sub["Genome_size"] / 1e9, sub["N50 Scaffold"],   # x in Gb
                 color=c, s=6, alpha=0.75, linewidths=0,
                 label=cls.capitalize(), zorder=3)

ax_c.set_yscale("log")
ax_c.set_xlim(0.5, 6.5)
ax_c.set_ylim(1e7, 7e8)    # 10 Mb – 700 Mb: puts 100 Mb at ~54 % height
ax_c.set_xticks([1, 2, 3, 4, 5, 6])
ax_c.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.0f} Gb"))
c_yticks = [1e7, 1e8]
ax_c.set_yticks(c_yticks)
ax_c.yaxis.set_major_formatter(mticker.FuncFormatter(bp_formatter))
ax_c.yaxis.set_minor_locator(mticker.NullLocator())
ax_c.set_xlabel("Genome size (Gb)", labelpad=3)
ax_c.set_ylabel("Scaffold N50", labelpad=3)
ax_c.legend(loc="upper left", handletextpad=0.3, labelspacing=0.2,
            borderpad=0.4, markerscale=1.5)
sns.despine(ax=ax_c)
add_panel_label(ax_c, "c")

# ---- Panel d: Contig N50 by class — horizontal box plots ----
d_classes = [c for c in CLASS_ORDER if c in df["class"].values]
d_classes_rev = list(reversed(d_classes))   # bottom-to-top

for i, cls in enumerate(d_classes_rev):
    sub = df[df["class"] == cls]["N50 Contig"].dropna()
    c = COLORS.get(cls, COLORS["other"])
    bp = ax_d.boxplot(
        np.log10(sub),
        positions=[i],
        vert=False,
        widths=0.5,
        patch_artist=True,
        medianprops={"color": "#222222", "linewidth": 0.75},
        boxprops={"facecolor": c, "alpha": 0.6, "linewidth": 0.5},
        whiskerprops={"linewidth": 0.5},
        capprops={"linewidth": 0.5},
        flierprops={"marker": "o", "markersize": 1.5, "alpha": 0.4,
                    "markerfacecolor": c, "linewidth": 0},
    )
    # Jittered strip
    jitter = np.random.default_rng(42).uniform(-0.18, 0.18, size=len(sub))
    ax_d.scatter(np.log10(sub), i + jitter,
                 color=c, alpha=0.45, s=2, linewidths=0, zorder=3)

ax_d.set_yticks(range(len(d_classes_rev)))
ax_d.set_yticklabels(
    [f"{c.capitalize()} (n={len(df[df['class']==c])})" for c in d_classes_rev]
)
ax_d.set_xlabel("Contig N50", labelpad=3)

# X axis: 1 Mb – 200 Mb covers p5–p95 of both classes.
# A few sub-Mb assemblies appear as fliers beyond the whiskers.
ax_d.set_xlim(6, 8.35)    # log10: 1 Mb to ~220 Mb
log_ticks_x = [6, 7, 8]
ax_d.set_xticks(log_ticks_x)
ax_d.set_xticklabels([bp_formatter(10**t, None) for t in log_ticks_x])
ax_d.xaxis.set_minor_locator(mticker.NullLocator())
sns.despine(ax=ax_d)
add_panel_label(ax_d, "d")

fig2.savefig(f"{OUT_DIR}assembly_quality_multipanel.pdf")
fig2.savefig(f"{OUT_DIR}assembly_quality_multipanel.png", dpi=300)
plt.close(fig2)
print("Saved: assembly_quality_multipanel.pdf / .png")

# ---------------------------------------------------------------------------
# Helper: joint plot with scatter + marginal histograms
# ---------------------------------------------------------------------------
def make_joint_figure(x_vals, y_vals, classes, colors_map,
                      xlabel, ylabel,
                      x_lim, y_lim,
                      x_ticks, y_ticks,
                      x_bins, y_bins,
                      x_fmt, y_fmt,
                      figsize=(140 * MM, 130 * MM)):
    """
    Bespoke joint scatter + marginals. All axes are LINEAR.
    bins are pre-computed edge arrays so each panel can be individually tuned.
    fmt callables: (value, pos) → string label.
    """
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(
        2, 2,
        width_ratios=[5, 1],
        height_ratios=[1, 5],
        hspace=0.05,
        wspace=0.05,
    )
    ax_main  = fig.add_subplot(gs[1, 0])
    ax_top   = fig.add_subplot(gs[0, 0], sharex=ax_main)
    ax_right = fig.add_subplot(gs[1, 1], sharey=ax_main)

    cls_list = [c for c in CLASS_ORDER if c in np.unique(classes)]

    # --- Main scatter ---
    for cls in cls_list:
        mask = (classes == cls).values
        c = colors_map.get(cls, COLORS["other"])
        ax_main.scatter(x_vals[mask], y_vals[mask],
                        color=c, s=9, alpha=0.78, linewidths=0, zorder=3,
                        label=cls.capitalize())

    ax_main.set_xlim(x_lim)
    ax_main.set_ylim(y_lim)
    ax_main.set_xticks(x_ticks)
    ax_main.set_yticks(y_ticks)
    ax_main.xaxis.set_major_formatter(mticker.FuncFormatter(x_fmt))
    ax_main.yaxis.set_major_formatter(mticker.FuncFormatter(y_fmt))
    ax_main.xaxis.set_minor_locator(mticker.NullLocator())
    ax_main.yaxis.set_minor_locator(mticker.NullLocator())
    ax_main.set_xlabel(xlabel, labelpad=3)
    ax_main.set_ylabel(ylabel, labelpad=3)
    ax_main.legend(loc="upper left", handletextpad=0.3,
                   labelspacing=0.2, borderpad=0.4, markerscale=1.5)
    sns.despine(ax=ax_main, trim=True)

    # --- Top marginal ---
    for cls in cls_list:
        mask = (classes == cls).values
        vals = x_vals[mask]
        c = colors_map.get(cls, COLORS["other"])
        ax_top.hist(vals, bins=x_bins, color=c, alpha=0.60,
                    histtype="stepfilled", edgecolor="white", linewidth=0.3)
        ax_top.hist(vals, bins=x_bins, color=c, alpha=0.9,
                    histtype="step", linewidth=0.6)

    ax_top.set_xlim(x_lim)
    ax_top.set_ylabel("n", fontsize=6, labelpad=2)
    ax_top.yaxis.set_major_locator(mticker.MaxNLocator(integer=True, nbins=3))
    ax_top.xaxis.set_tick_params(labelbottom=False)
    ax_top.xaxis.set_minor_locator(mticker.NullLocator())
    sns.despine(ax=ax_top, trim=True)

    # --- Right marginal ---
    for cls in cls_list:
        mask = (classes == cls).values
        vals = y_vals[mask]
        c = colors_map.get(cls, COLORS["other"])
        ax_right.hist(vals, bins=y_bins, color=c, alpha=0.60,
                      histtype="stepfilled", edgecolor="white", linewidth=0.3,
                      orientation="horizontal")
        ax_right.hist(vals, bins=y_bins, color=c, alpha=0.9,
                      histtype="step", linewidth=0.6,
                      orientation="horizontal")

    ax_right.set_ylim(y_lim)
    ax_right.set_xlabel("n", fontsize=6, labelpad=2)
    ax_right.xaxis.set_major_locator(mticker.MaxNLocator(integer=True, nbins=3))
    ax_right.yaxis.set_tick_params(labelleft=False)
    ax_right.yaxis.set_minor_locator(mticker.NullLocator())
    sns.despine(ax=ax_right, trim=True)

    return fig, ax_main, ax_top, ax_right


# ---------------------------------------------------------------------------
# Figure 3 — Genome size vs Scaffold N50 with marginal histograms
#
# Both axes LINEAR. Y in Mb, X in Gb.
# Tight limits focus on the bulk of the data; the 3 extreme outliers
# (1 mammal at 90 Kb, 1 bird at 6.9 Mb, 2 mammals at 5.5–5.6 Gb) fall
# outside the window — the scatter already labels them in panel c.
# ---------------------------------------------------------------------------
bm = df[df["class"].isin(["birds", "mammals"])].dropna(
    subset=["Genome_size", "N50 Scaffold"]).copy()
bm["gs_gb"]  = bm["Genome_size"] / 1e9
bm["n50_mb"] = bm["N50 Scaffold"] / 1e6

X3_LIM = (0.8, 4.5)    # Gb — covers p2–p98 of both classes
Y3_LIM = (0, 650)      # Mb — linear, shows full spread incl. 4 large-chromosome mammals

fig3, _, _, _ = make_joint_figure(
    x_vals   = bm["gs_gb"],
    y_vals   = bm["n50_mb"],
    classes  = bm["class"],
    colors_map = COLORS,
    xlabel   = "Genome size (Gb)",
    ylabel   = "Scaffold N50 (Mb)",
    x_lim    = X3_LIM,
    y_lim    = Y3_LIM,
    x_ticks  = [1, 2, 3, 4],
    y_ticks  = [0, 100, 200, 300, 400, 500, 600],
    x_bins   = np.linspace(X3_LIM[0], X3_LIM[1], 30),
    y_bins   = np.linspace(Y3_LIM[0], Y3_LIM[1], 30),
    x_fmt    = lambda x, _: f"{x:.0f} Gb",
    y_fmt    = lambda x, _: f"{int(x)} Mb",
)
fig3.savefig(f"{OUT_DIR}genome_size_vs_scaffold_n50_joint.pdf")
fig3.savefig(f"{OUT_DIR}genome_size_vs_scaffold_n50_joint.png", dpi=300)
plt.close(fig3)
print("Saved: genome_size_vs_scaffold_n50_joint.pdf / .png")

# ---------------------------------------------------------------------------
# Figure 4 — Contig N50 vs Genome size with marginal histograms
# Both axes LINEAR. Clip extreme short-read outliers (< 1 Mb Contig N50).
# ---------------------------------------------------------------------------
bm2 = df[df["class"].isin(["birds", "mammals"])].dropna(
    subset=["Genome_size", "N50 Contig"]).copy()
bm2["gs_gb"]   = bm2["Genome_size"] / 1e9
bm2["ctg_mb"]  = bm2["N50 Contig"] / 1e6
bm2 = bm2[bm2["ctg_mb"] >= 1]   # drop sub-Mb short-read outliers

X4_LIM = (0.8, 4.5)    # Gb
Y4_LIM = (0, 170)      # Mb — covers p2–p98; a handful > 170 Mb fall outside

fig4, _, _, _ = make_joint_figure(
    x_vals   = bm2["gs_gb"],
    y_vals   = bm2["ctg_mb"],
    classes  = bm2["class"],
    colors_map = COLORS,
    xlabel   = "Genome size (Gb)",
    ylabel   = "Contig N50 (Mb)",
    x_lim    = X4_LIM,
    y_lim    = Y4_LIM,
    x_ticks  = [1, 2, 3, 4],
    y_ticks  = [0, 50, 100, 150],
    x_bins   = np.linspace(X4_LIM[0], X4_LIM[1], 30),
    y_bins   = np.linspace(Y4_LIM[0], Y4_LIM[1], 30),
    x_fmt    = lambda x, _: f"{x:.0f} Gb",
    y_fmt    = lambda x, _: f"{int(x)} Mb",
)
fig4.savefig(f"{OUT_DIR}contig_n50_vs_genome_size_joint.pdf")
fig4.savefig(f"{OUT_DIR}contig_n50_vs_genome_size_joint.png", dpi=300)
plt.close(fig4)
print("Saved: contig_n50_vs_genome_size_joint.pdf / .png")
