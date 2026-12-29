"""Dark figures for the bergstromgis.com page, built from the notebooks' saved results.

Run after notebooks 01-04:   ~/miniconda3/envs/geo/bin/python make_figures.py
Needs the Archive drive for the two satellite pictures (it reads two nightly files).
Writes figures/hero_dark.png (1200x630 card), trend_dark.png, provinces_dark.png,
collapse_dark.png and shortfall_dark.png. An optional argument sends the output elsewhere.
"""
import os
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from scipy.ndimage import binary_dilation

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CLIP = Path(os.environ.get("CUBA_ROOT", "/Volumes/Archive/cuba-blackouts")) / "clipped"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)

CREDIT = "Brian Bergstrom  ·  December 2026  ·  bergstromgis.com"
SAT = "Satellite: NASA Black Marble (VIIRS VNP46A2), clear nights only."
W, N, E, S = -85.0, 23.4, -74.0, 19.75

# bergstromgis.com brand tokens
BG, TEXT, SUB, MUTED, LAND = "#120D0B", "#F1E7D6", "#D8CAB4", "#B4A28C", "#2A201B"
ORANGE = "#e76624"
UNLIT, CLOUD, BORDER = "#1d1613", "#4d433c", "#3d322b"
# night lights: one warm hue, dark to bright (brighter = more light)
LIGHTS = LinearSegmentedColormap.from_list("lights", [UNLIT, "#4a2210", "#9a4214", ORANGE, "#f5a36a", "#fde9d2"])
HALO = [pe.withStroke(linewidth=3, foreground=BG)]
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": TEXT, "axes.edgecolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": MUTED})

prov = gpd.read_file(DATA / "cuba_provinces.geojson")[["shapeName", "geometry"]].rename(columns={"shapeName": "province"})
pid = np.load(DATA / "province_grid.npy")
land = pid > 0
baseline = np.load(DATA / "baseline_ref.npy")
base2d = np.zeros(pid.shape, "float32"); base2d[land] = baseline
island = pd.read_csv(DATA / "nightly_island_v2.csv", parse_dates=["date"])
summary = pd.read_csv(DATA / "province_summary.csv", index_col=0)
LAT_ASPECT = 1 / np.cos(np.radians(21.6))


def picture(img):
    """RGB image: sea = background, unlit land = dark, cloud = grey, light on a log scale."""
    v = np.log10(np.clip(img, 0.3, 300))
    rgba = LIGHTS(Normalize(np.log10(0.3), np.log10(80), clip=True)(v))
    cloud = binary_dilation(np.isnan(img), iterations=2)     # cloud edges often slip through the cloud flag
    rgba[cloud] = matplotlib.colors.to_rgba(CLOUD)
    rgba[~land] = matplotlib.colors.to_rgba(BG)
    return rgba


def night(date):
    z = np.load(CLIP / f"{date}.npz")
    img = z["radiance"].astype(float)
    img[~np.isin(z["quality"], [0, 1])] = np.nan
    return img


def map_ax(ax, rgba):
    ax.set_facecolor(BG)
    ax.imshow(rgba, extent=(W, E, S, N), interpolation="nearest")
    prov.boundary.plot(ax=ax, color=BORDER, lw=0.4)
    ax.set_xlim(-85.0, -74.1); ax.set_ylim(19.8, 23.3)
    ax.set_aspect(LAT_ASPECT); ax.set_axis_off()


def footer(fig, source, y=0.02):
    fig.text(0.015, y + 0.035, source, fontsize=8, color=MUTED, ha="left", va="bottom")
    fig.text(0.015, y, CREDIT, fontsize=8, color=MUTED, ha="left", va="bottom")


# ---------- hero: then and now ----------
def hero():
    fig = plt.figure(figsize=(12, 6.3), dpi=100, facecolor=BG)
    for k, (img, label, note) in enumerate([
            (base2d, "A typical night, early 2024", "100% of normal light"),
            (night("2026-07-29"), "July 29, 2026", "25% of normal light")]):
        ax = fig.add_axes([0.03, 0.52 - k * 0.47, 0.94, 0.45])
        map_ax(ax, picture(img))
        ax.text(0.985, 0.93, label, transform=ax.transAxes, ha="right", va="top", fontsize=17, color=TEXT,
                fontweight="bold", path_effects=HALO)
        ax.text(0.985, 0.74, note, transform=ax.transAxes, ha="right", va="top", fontsize=12, color=SUB,
                path_effects=HALO)
    fig.text(0.015, 0.015, "Cuba at 1:30 am, NASA Black Marble. Grey = cloud.", fontsize=9, color=MUTED)
    fig.text(0.985, 0.015, "bergstromgis.com", fontsize=9, color=MUTED, ha="right")
    fig.savefig(OUT / "hero_dark.png", dpi=100, facecolor=BG)
    plt.close(fig)


# ---------- monthly trend ----------
def trend():
    v = island[(island.clear >= 0.4) & (island.date >= "2024-01-01") & (island.date < "2026-11-01")]
    m = v.groupby(v.date.dt.to_period("M"))["index"].median()
    fig, ax = plt.subplots(figsize=(11, 5.2), facecolor=BG)
    ax.set_facecolor(BG)
    x = np.arange(len(m))
    ax.bar(x, m.values, width=0.72, color=ORANGE)
    ax.axhline(100, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    ax.text(len(m) - 0.4, 102, "a typical night in early 2024 = 100%", color=MUTED, fontsize=9, ha="right", va="bottom")
    for i in [0, list(m.index.astype(str)).index("2026-03"), list(m.index.astype(str)).index("2026-07"), len(m) - 1]:
        ax.text(x[i], m.iloc[i] + 2.5, f"{m.iloc[i]:.0f}%", ha="center", va="bottom", fontsize=10, color=TEXT,
                fontweight="bold")
    labels = [p.strftime("%b") if p.month in (1, 4, 7, 10) else "" for p in m.index]
    ax.set_xticks(x, labels, fontsize=9)
    for yr in (2024, 2025, 2026):
        i = [k for k, p in enumerate(m.index) if p.year == yr]
        ax.text(np.mean(i), -15, str(yr), ha="center", fontsize=10, color=SUB, transform=ax.transData)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.set_yticks([0, 50, 100], ["0%", "50%", "100%"], fontsize=9)
    ax.tick_params(length=0)
    ax.set_ylim(0, 125); ax.set_xlim(-0.7, len(m) - 0.3)
    ax.set_title("Cuba's night light, month by month", loc="left", fontsize=14, color=TEXT, pad=14)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.88, bottom=0.21)
    footer(fig, "Median of the clear nights each month, total light from normally lit places. " + SAT)
    fig.savefig(OUT / "trend_dark.png", dpi=150, facecolor=BG)
    plt.close(fig)


# ---------- province map ----------
def provinces():
    col = "recent (Jun 2026 on)"
    m = prov.merge(summary[[col]], left_on="province", right_index=True)
    cmap = LinearSegmentedColormap.from_list("left", ["#3b1d0f", "#8a3d12", ORANGE, "#f5a36a"])
    fig, ax = plt.subplots(figsize=(12, 5.6), facecolor=BG)
    ax.set_facecolor(BG)
    m.plot(column=col, cmap=cmap, vmin=30, vmax=62, edgecolor=BG, linewidth=1.0, ax=ax)
    offsets = {"Havana": (-1.1, 0.3), "Mayabeque": (0.35, 0.4), "Artemisa": (-0.3, -0.75),
               "Isle of Youth": (0, -0.55), "Cienfuegos": (-0.2, -0.75), "Sancti Spiritus": (0.1, -0.7)}
    for _, r in m.iterrows():
        pt = r.geometry.representative_point()
        dx, dy = offsets.get(r.province, (0, 0))
        ax.annotate(f"{r.province}\n{r[col]:.0f}%", (pt.x, pt.y), xytext=(pt.x + dx, pt.y + dy),
                    ha="center", va="center", fontsize=8.5, color=TEXT, path_effects=HALO,
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6) if (dx or dy) else None)
    ax.set_xlim(-85.0, -74.1); ax.set_ylim(19.6, 23.75); ax.set_aspect(LAT_ASPECT); ax.set_axis_off()
    ax.set_title("How much of its early-2024 light each province had, June to October 2026",
                 loc="left", fontsize=13, color=TEXT, pad=10)
    ax.text(0.0, 0.02, "Brighter = more of its light left", transform=ax.transAxes, fontsize=9, color=SUB)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.9, bottom=0.11)
    footer(fig, "Median of clear nights from June 1, 2026, each province against its own early 2024. " + SAT)
    fig.savefig(OUT / "provinces_dark.png", dpi=150, facecolor=BG)
    plt.close(fig)


# ---------- the darkest night ----------
def collapse():
    fig = plt.figure(figsize=(12, 7.6), facecolor=BG)
    for k, (img, label, note) in enumerate([
            (base2d, "A typical night, early 2024", ""),
            (night("2025-03-15"), "March 15, 2025, 1:30 am",
             "5½ hours after the grid collapsed\n17% of normal light")]):
        ax = fig.add_axes([0.02, 0.53 - k * 0.44, 0.96, 0.42])
        map_ax(ax, picture(img))
        ax.text(0.985, 0.95, label, transform=ax.transAxes, ha="right", va="top", fontsize=15, color=TEXT,
                fontweight="bold", path_effects=HALO)
        if note:
            ax.text(0.985, 0.8, note, transform=ax.transAxes, ha="right", va="top", fontsize=11, color=SUB,
                    path_effects=HALO, linespacing=1.5)
    footer(fig, "Grey = cloud (and its edges). The bright dots on the north coast on March 15 are oil-field gas flares. "
                "NASA Black Marble (VIIRS VNP46A2).", y=0.01)
    fig.savefig(OUT / "collapse_dark.png", dpi=150, facecolor=BG)
    plt.close(fig)


# ---------- shortfall vs light ----------
def shortfall():
    u = pd.read_csv(DATA / "une" / "daily.csv", parse_dates=["note_date"])
    flag = lambda c: u[c].astype(str).str.lower().eq("true")
    u = u[(u.note_type == "daily_report") & ~flag("needs_review") & ~flag("grid_collapse")]
    u = u.dropna(subset=["prev_day_max_affectation_mw"]).drop_duplicates("note_date").set_index("note_date")
    news = pd.read_csv(DATA / "news_events.csv", parse_dates=["first_night_after"])
    after = {d + pd.Timedelta(days=k) for d in news.first_night_after for k in range(4)}
    v = island[island.clear >= 0.4].set_index("date")
    x = v.join(u.prev_day_max_affectation_mw.rename("mw"), how="inner")     # note date = the night after
    x = x[~x.index.isin(after) & (x.index >= "2024-01-02")]
    edges = [0, 1000, 1500, 1750, 2000, 2250, 9999]
    labels = ["under\n1,000", "1,000 to\n1,500", "1,500 to\n1,750", "1,750 to\n2,000", "2,000 to\n2,250", "over\n2,250"]
    g = x.groupby(pd.cut(x.mw, edges, labels=labels), observed=False)["index"].agg(["median", "size"])
    rho = x[["mw", "index"]].corr("spearman").iloc[0, 1]
    print(f"shortfall pairs: {len(x)}, rho {rho:.2f}\n{g.round(0)}")

    fig, ax = plt.subplots(figsize=(11, 5.2), facecolor=BG)
    ax.set_facecolor(BG)
    xs = np.arange(len(g))
    ax.bar(xs, g["median"], width=0.66, color=ORANGE)
    for i, (med, n) in enumerate(zip(g["median"], g["size"])):
        ax.text(i, med + 2.5, f"{med:.0f}%", ha="center", va="bottom", fontsize=12, color=TEXT, fontweight="bold")
        ax.text(i, 4, f"{n} nights", ha="center", va="bottom", fontsize=8, color=BG)
    ax.axhline(100, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    ax.set_xticks(xs, labels, fontsize=10)
    ax.set_xlabel("Power company's shortfall at the evening peak (megawatts)", fontsize=10, color=SUB, labelpad=10)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.set_yticks([0, 50, 100], ["0%", "50%", "100%"], fontsize=9); ax.tick_params(length=0)
    ax.set_ylim(0, 118)
    ax.set_title("The bigger the evening's shortfall, the darker the night", loc="left", fontsize=14, color=TEXT, pad=14)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.88, bottom=0.25)
    footer(fig, "Light at 1:30 am vs a typical early-2024 night (median). Nights right after grid collapses left out. "
                "Shortfall: Unión Eléctrica via Cubadebate, compiled by Cuba_FSI.")
    fig.savefig(OUT / "shortfall_dark.png", dpi=150, facecolor=BG)
    plt.close(fig)


if __name__ == "__main__":
    for f in (hero, trend, provinces, collapse, shortfall):
        f()
        print("done:", f.__name__)
