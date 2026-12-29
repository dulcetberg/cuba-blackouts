import json
from pathlib import Path
cells = []
def md(s): cells.append({"id": f"c{len(cells):02d}", "cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"id": f"c{len(cells):02d}", "cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md(r"""
# 02 · Cuba's lights by province, and each collapse up close

Notebook 01 measured the whole island every night. This one:

0. **Removes gas flares** and caps one-night flare-ups (oil fields and refineries burn gas whether the grid is up or not).
1. **Fixes the 100% line**, so that 100 = a typical early-2024 night (in 01, typical nights came out around 120).
2. Adds a **smoothed trend line**, so the shape shows through the night-to-night noise.
3. **Checks every news date** night by night, with a picture of each, because two collapses (Dec 2024, Sep 2025) showed no drop in 01.
4. Looks at the **odd bright spike** in August 2025.
5. Measures **every province** every night, and groups them into **Havana, the west, the centre and the east**.
6. Draws a **recovery curve** for each collapse: how fast each region came back.

**To run:** Archive drive plugged in (it reads the small nightly files notebook 01 made), `conda activate geo`, run the cells in order. Nothing is downloaded. The two slow cells (sections 0 and 1) take about 5 to 15 minutes together.

Judgement calls are marked **Choice:**.
""")

code(r"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

PROJECT = Path(os.environ.get("CUBA_PROJECT", Path.home() / "cuba-blackouts"))
DATA = PROJECT / "data"
FIG = PROJECT / "figures"
ROOT = Path(os.environ.get("CUBA_ROOT", "/Volumes/Archive/cuba-blackouts"))
CLIP = ROOT / "clipped"
REF_START = os.environ.get("CUBA_REF_START", "2024-01-01")
REF_END = os.environ.get("CUBA_REF_END", "2024-09-30")
W, N, E, S = -85.0, 23.4, -74.0, 19.75

ISLAND_CLEAR = 0.4     # same as notebook 01
PART_CLEAR = 0.5       # Choice: provinces and regions are smaller, so ask for half their light to be visible

# Chart colours (one fixed order, never reshuffled)
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e3e3e3"
REGION_COLOURS = {"Havana": "#257de0", "West": "#f47230", "Centre": "#00b894", "East": "#f2a600"}
plt.rcParams.update({"axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})

prov = gpd.read_file(DATA / "cuba_provinces.geojson")[["shapeName", "geometry"]].rename(columns={"shapeName": "province"})
prov = prov.sort_values("province").reset_index(drop=True)
prov["pid"] = np.arange(1, len(prov) + 1)               # same numbering as notebook 01
pid = np.load(DATA / "province_grid.npy")
land = pid > 0
baseline = np.load(DATA / "baseline_ref.npy")           # per land pixel, from notebook 01
lit = baseline >= 1.0
nightly = pd.read_csv(DATA / "nightly_island.csv", parse_dates=["date"])

print("Archive drive readable:", CLIP.exists(), "|", len(list(CLIP.glob("*.npz"))), "nightly files")
print(len(prov), "provinces,", int(lit.sum()), "lit pixels,", len(nightly), "nights from notebook 01")
""")

md(r"""
## 0 · Gas flares

Cuba's north-coast oil fields (Boca de Jaruco, Santa Cruz del Norte, Varadero) and the Cienfuegos refinery burn off gas in open flares. Flares are bright, they flicker from night to night, and they **don't go out in a blackout**. In a first test run, Mayabeque came out at 133% of normal for summer 2026 because of them.

**Choice:** a pixel is a **flare** if, on at least **15%** of clear early-2024 nights, it was more than **3 times** its normal brightness, and its normal brightness is at least **10**. Flares are left out everywhere. Dim pixels triple easily from noise alone, so they aren't flagged; the cap below handles them.
""")

code(r"""
ref_nights = nightly[(nightly.date >= REF_START) & (nightly.date <= REF_END)].date
bl = baseline[lit]
seen = np.zeros(lit.sum()); bright = np.zeros(lit.sum())
for d in ref_nights:
    z = np.load(CLIP / f"{d.date()}.npz")
    r = z["radiance"][land][lit]
    ok = np.isin(z["quality"][land][lit], [0, 1]) & np.isfinite(r)
    seen[ok] += 1; bright[ok & (r > 3 * bl)] += 1
flare_lit = (bright / np.maximum(seen, 1) >= 0.15) & (bl >= 10)

flare = np.zeros(pid.shape, bool)
flare.flat[np.flatnonzero(land)[np.flatnonzero(lit)[flare_lit]]] = True
np.save(DATA / "flare_pixels.npy", flare)
names = dict(zip(prov.pid, prov.province))
print(f"{flare.sum()} flare pixels, {bl[flare_lit].sum() / bl.sum():.1%} of Cuba's normal light")
print(pd.Series([names[p] for p in pid[flare]]).value_counts().to_dict())

rr, cc = np.nonzero(flare)
fig, ax = plt.subplots(figsize=(14, 4))
prov.plot(ax=ax, color="#f2f2f2", edgecolor="white", lw=0.6)
ax.scatter(W + (cc + 0.5) / 240, N - (rr + 0.5) / 240, s=14, color="#e24d8b", zorder=3)
ax.set_title("Pixels left out as gas flares", color=INK, loc="left"); ax.set_axis_off()
fig.tight_layout()
""")

md(r"""
## 1 · Every province, every night (the slow cell)

For each night and each province: the light from that province's lit pixels that were clear that night, divided by what those same pixels give off normally. The island is the sum of all 16.

**Choice:** each pixel is **capped at twice its normal** brightness. A blackout is a drop, so the cap never hides one; it only stops a fire, a lightning flash or a stray flare from making a night look brighter than it was.

**Regions** (Choice: the usual west/centre/east split, with Havana on its own):
- **West:** Pinar del Rio, Artemisa, Mayabeque, Isle of Youth
- **Centre:** Matanzas, Cienfuegos, Villa Clara, Sancti Spiritus, Ciego de Avila, Camagüey
- **East:** Las Tunas, Holguín, Granma, Santiago de Cuba, Guantánamo
""")

code(r"""
REGIONS = {"Havana": ["Havana"],
           "West": ["Pinar del Rio", "Artemisa", "Mayabeque", "Isle of Youth"],
           "Centre": ["Matanzas", "Cienfuegos", "Villa Clara", "Sancti Spiritus", "Ciego de Avila", "Camagüey"],
           "East": ["Las Tunas", "Holguín", "Granma", "Santiago de Cuba", "Guantánamo"]}
assert sorted(sum(REGIONS.values(), [])) == sorted(prov.province), "region lists don't match the province names"

use = np.zeros(pid.shape, bool); use[land] = lit
use &= ~flare
base2d = np.zeros(pid.shape, "float64"); base2d[land] = baseline
K = len(prov) + 1
base_all = np.bincount(pid[use], weights=base2d[use], minlength=K)
print("lit pixels used per province:", dict(zip(prov.province, np.bincount(pid[use], minlength=K)[1:])))

out = DATA / "nightly_province_raw.csv"
if out.exists():
    raw = pd.read_csv(out, parse_dates=["date"])
    print("already done, loaded", out.name, "(delete it to recompute)")
else:
    recs, t0 = [], pd.Timestamp.now()
    dates = nightly.date.tolist()
    for i, d in enumerate(dates, 1):
        z = np.load(CLIP / f"{d.date()}.npz")
        rad = z["radiance"]
        ok = use & np.isin(z["quality"], [0, 1]) & np.isfinite(rad)
        capped = np.minimum(rad[ok].astype("float64"), 2 * base2d[ok])
        light = np.bincount(pid[ok], weights=capped, minlength=K)
        base_ok = np.bincount(pid[ok], weights=base2d[ok], minlength=K)
        for p in prov.itertuples():
            recs.append((d, p.province, light[p.pid], base_ok[p.pid], base_all[p.pid]))
        if i % 100 == 0 or i == len(dates):
            print(f"{i}/{len(dates)} nights, {(pd.Timestamp.now() - t0).seconds / 60:.1f} min")
    raw = pd.DataFrame(recs, columns=["date", "province", "light", "base_clear", "base_all"])
    raw.to_csv(out, index=False)

def rescale(df, ratio_col, clear_col, clear_min):
    ref = df[(df.date >= REF_START) & (df.date <= REF_END) & (df[clear_col] >= clear_min)]
    factor = ref[ratio_col].median()
    return df[ratio_col] / factor * 100, factor

def measure(df, key, clear_min):
    g = df.groupby(["date", key])[["light", "base_clear", "base_all"]].sum().reset_index()
    g["clear"] = g.base_clear / g.base_all
    g["ratio"] = g.light / g.base_clear.where(g.base_clear > 0)
    parts = []
    for name, sub in g.groupby(key):
        sub = sub.copy()
        sub["index"], sub["factor"] = rescale(sub, "ratio", "clear", clear_min)
        parts.append(sub)
    return pd.concat(parts)[["date", key, "clear", "ratio", "factor", "index"]]

raw["region"] = raw.province.map({p: r for r, ps in REGIONS.items() for p in ps})
raw["island"] = "Cuba"
by_prov = measure(raw, "province", PART_CLEAR)
by_region = measure(raw, "region", PART_CLEAR)
island = measure(raw, "island", ISLAND_CLEAR)
by_prov.to_csv(DATA / "nightly_province.csv", index=False)
by_region.to_csv(DATA / "nightly_region.csv", index=False)
island.to_csv(DATA / "nightly_island_v2.csv", index=False)
print(len(by_prov), "province-nights,", len(by_region), "region-nights,", len(island), "island nights")
""")

md(r"""
## 2 · Fix the 100% line

In notebook 01, "normal" was each pixel's own median, added up. Adding medians gives a lower total than a typical whole night, so ordinary early-2024 nights averaged about 120%.

**Choice:** divide every night by the **median night** of January to September 2024 (clear-enough nights only). Now 100 = a typical early-2024 night. Section 1 already did this for every province, region and the island; this cell just shows the effect, next to notebook 01's line.
""")

code(r"""
v = island[island.clear >= ISLAND_CLEAR].copy()
print(f"typical early-2024 night was {island.factor.iloc[0]:.0%} of notebook 01's 100; that is now 100")
print(f"{len(v)} clear-enough nights of {len(island)}")
old = nightly.set_index("date").light_vs_normal * 100
new = island.set_index("date")["index"]
print("darkest nights, notebook 01 line vs this one (flares out, capped, rescaled):")
pd.DataFrame({"01": old, "02": new, "clear": island.set_index("date").clear}).loc[v.nsmallest(8, "index").date].round(2)
""")

md(r"""
## 3 · The trend

The nightly line is noisy: haze, moonlight and the viewing angle move it ±30% on ordinary nights. **Choice:** a **31-night rolling median** (15 nights either side), using clear-enough nights only. A median ignores single bad nights, so a one-night collapse won't move it much; it shows the **lasting** level.
""")

code(r"""
trend = v.set_index("date")["index"].rolling("31D", center=True, min_periods=8).median()
monthly = v.groupby(v.date.dt.to_period("M"))["index"].agg(["median", "count"]).round(0)

fig, ax = plt.subplots(figsize=(14, 4.8))
ax.scatter(v.date, v["index"], s=5, color="#9dc8f7", label="each clear-enough night", zorder=2)
ax.plot(trend.index, trend.values, lw=2, color="#1757ac", label="31-night rolling median", zorder=3)
ax.axhline(100, color=INK2, lw=0.8, ls="--")
ax.text(v.date.max(), 98, "typical early-2024 night ", color=INK2, fontsize=8, va="top", ha="right")
ax.set_ylim(0, 160); ax.set_ylabel("Light vs a typical early-2024 night (%)")
ax.set_title("Cuba's lights, Jan 2024 to the latest NASA data", color=INK, loc="left")
ax.legend(frameon=False, loc="upper right")
fig.tight_layout(); fig.savefig(FIG / "02_island_trend.png", dpi=150)

print("Monthly median (clear-enough nights), and how many nights it rests on:")
monthly.T
""")

md(r"""
## 4 · Every news date, night by night

The satellite passes at about **1:30 am**. A collapse that starts during the day on the 18th first shows on the night dated the **19th**. So for each date we look at that night and the three after it.

These dates are from news reports, collected when notebook 01 was written (March 3 and May 14, 2026 are regional collapses, west and east). **Two of them need checking against the original reports** (Dec 4, 2024 and Sep 10, 2025), because notebook 01 found no drop the night after. Possible reasons: power was back by 1:30 am, the date in my list is wrong, or the collapse was not truly island-wide.
""")

code(r"""
NEWS = {"2024-10-18": "Guiteras trips, nationwide", "2024-11-06": "Hurricane Rafael",
        "2024-12-04": "nationwide", "2025-09-10": "nationwide",
        "2026-03-03": "west", "2026-03-16": "nationwide", "2026-05-14": "east", "2026-07-14": "nationwide", "2026-08-02": "nationwide",
        "2026-09-18": "nationwide"}

rows = []
by_date = island.set_index("date")
for d, label in NEWS.items():
    for k in range(0, 4):
        day = pd.Timestamp(d) + pd.Timedelta(days=k)
        r = by_date.loc[day] if day in by_date.index else None
        rows.append({"event": f"{d} {label}", "night": day.date(), "day": f"+{k}",
                     "light %": None if r is None else round(r["index"]),
                     "clear %": None if r is None else round(r["clear"] * 100),
                     "readable": "no file" if r is None else ("yes" if r["clear"] >= ISLAND_CLEAR else "too cloudy")})
check = pd.DataFrame(rows)
check.to_csv(DATA / "news_dates_check.csv", index=False)
check
""")

md(r"""
A picture of each event: for every news date, the **clearest** night out of the four (day 0 to day +3). Grey = cloud, no reading. Compare against the normal picture at the top.
""")

code(r"""
cmap = plt.get_cmap("magma").copy(); cmap.set_bad("#6b6b6b")
outside = pid == 0

def night_image(d):
    z = np.load(CLIP / f"{d.date()}.npz")
    img = z["radiance"].astype(float)
    img[~np.isin(z["quality"], [0, 1])] = np.nan
    return img

def draw(ax, img, title):
    shown = np.log10(np.clip(img, 0.3, 300)); shown[outside] = np.log10(0.3)
    ax.imshow(shown, cmap=cmap, vmin=np.log10(0.3), vmax=np.log10(100), extent=(W, E, S, N))
    prov.boundary.plot(ax=ax, color="white", lw=0.2, alpha=0.4)
    ax.set_title(title, color="white", fontsize=9); ax.set_axis_off()

normal_img = np.zeros(pid.shape, dtype="float32"); normal_img[land] = baseline
fig, axes = plt.subplots(6, 2, figsize=(14, 15.5), facecolor="black")
axes = axes.ravel()
draw(axes[0], normal_img, "Normal (median, Jan to Sep 2024)")
axes[1].set_axis_off()
for ax, (d, label) in zip(axes[2:], NEWS.items()):
    c = check[check.event == f"{d} {label}"].dropna(subset=["clear %"])
    if c.empty:
        ax.set_axis_off(); ax.set_title(f"{d} {label}: no file", color="white", fontsize=9); continue
    best = c.loc[c["clear %"].idxmax()]
    draw(ax, night_image(pd.Timestamp(best.night)),
         f"{label} | night {best.night} ({best.day}) | light {best['light %']}%, clear {best['clear %']}%")
fig.tight_layout(); fig.savefig(FIG / "02_news_nights.png", dpi=130, facecolor="black")
""")

md(r"""
## 5 · The bright spike in August 2025

One night in 01 came out at 260%, which no grid does. Likely causes: a big fire, lightning in the frame, moonlight the correction missed, or a sensor glitch. The cap in section 1 already limits it. Here are the brightest nights **in notebook 01's line** and how they come out now, and a picture of the top one.
""")

code(r"""
v01 = nightly[nightly.clear >= ISLAND_CLEAR]
bright = v01.nlargest(5, "light_vs_normal")[["date", "light_vs_normal", "clear"]].copy()
bright["01 line %"] = (bright.light_vs_normal * 100).round(0)
bright["now %"] = bright.date.map(island.set_index("date")["index"]).round(0)
print(bright[["date", "01 line %", "now %", "clear"]].round(2).to_string(index=False))
top = bright.date.iloc[0]
fig, axes = plt.subplots(2, 1, figsize=(14, 7.5), facecolor="black")
draw(axes[0], normal_img, "Normal (median, Jan to Sep 2024)")
draw(axes[1], night_image(top), f"Brightest night: {top.date()}")
fig.tight_layout()
""")

md(r"""
**Choice:** if the top night looks like a glitch (light where there are no towns, or a stripe), we never quote it. The rolling median ignores it anyway.

## 6 · Havana, the regions, every province
""")

md(r"""
### Havana, west, centre, east

Monthly median of each region's clear-enough nights. 100 = that region's own typical early-2024 night, so the lines show how much each region **lost**, not which is brighter.
""")

code(r"""
rv = by_region[by_region.clear >= PART_CLEAR].copy()
rv["month"] = rv.date.dt.to_period("M").dt.to_timestamp() + pd.Timedelta(days=14)
rm = rv.groupby(["region", "month"])["index"].median().unstack(0)

fig, ax = plt.subplots(figsize=(14, 5))
for r, colour in REGION_COLOURS.items():
    ax.plot(rm.index, rm[r], lw=2, color=colour, marker="o", ms=3)
    last = rm[r].dropna()
    ax.text(last.index[-1] + pd.Timedelta(days=12), last.iloc[-1], r, color=INK, fontsize=9, va="center")
ax.axhline(100, color=INK2, lw=0.8, ls="--")
ax.set_ylim(0, 160); ax.set_ylabel("Monthly median light vs own early-2024 (%)")
ax.set_xlim(rm.index.min() - pd.Timedelta(days=15), rm.index.max() + pd.Timedelta(days=60))
ax.set_title("Which part of Cuba lost the most light", color=INK, loc="left")
fig.tight_layout(); fig.savefig(FIG / "02_regions_monthly.png", dpi=150)
rm.round(0).T
""")

md(r"""
### Every province

**Choice:** "recent" = **June 2026 to the latest data**, when the island trend sits lowest. "2025" = all of 2025. Both are the median of that province's clear-enough nights.
""")

code(r"""
pv = by_prov[by_prov.clear >= PART_CLEAR]
summary = pd.DataFrame({
    "2025": pv[pv.date.dt.year == 2025].groupby("province")["index"].median(),
    "recent (Jun 2026 on)": pv[pv.date >= "2026-06-01"].groupby("province")["index"].median(),
    "recent nights": pv[pv.date >= "2026-06-01"].groupby("province").size(),
}).round(0).sort_values("recent (Jun 2026 on)")
summary["region"] = summary.index.map({p: r for r, ps in REGIONS.items() for p in ps})
summary.to_csv(DATA / "province_summary.csv")
summary
""")

code(r"""
# Map: darker blue = less light left (one hue, light to dark)
m = prov.merge(summary, left_on="province", right_index=True)
blues = LinearSegmentedColormap.from_list("loss", ["#0e3d7e", "#2370cd", "#6aabf1", "#cce3fd"])
fig, ax = plt.subplots(figsize=(14, 5.5))
m.plot(column="recent (Jun 2026 on)", cmap=blues, vmin=30, vmax=100, edgecolor="white", linewidth=0.8, ax=ax,
       legend=True, legend_kwds={"label": "Light, Jun 2026 on, vs own early-2024 (%)", "shrink": 0.6})
for _, row in m.iterrows():
    pt = row.geometry.representative_point()
    text = (pt.x, pt.y)
    if row.province == "Havana":                      # tiny province: label out in the sea with a pointer
        text = (pt.x - 0.7, pt.y + 0.3)
    ax.annotate(f"{row.province}\n{row['recent (Jun 2026 on)']:.0f}%", (pt.x, pt.y), xytext=text, ha="center", va="center",
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6) if text != (pt.x, pt.y) else None,
                fontsize=7, color=INK, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))
ax.set_axis_off(); ax.set_title("How much of each province's light is left (June 2026 to latest)", color=INK, loc="left", pad=28)
fig.tight_layout(); fig.savefig(FIG / "02_province_map.png", dpi=150)
""")

code(r"""
# Small multiples: monthly median per province, same scale everywhere, ordered west to east
order = ["Pinar del Rio", "Artemisa", "Havana", "Mayabeque", "Isle of Youth", "Matanzas", "Cienfuegos", "Villa Clara",
         "Sancti Spiritus", "Ciego de Avila", "Camagüey", "Las Tunas", "Holguín", "Granma", "Santiago de Cuba", "Guantánamo"]
pm = pv.assign(month=pv.date.dt.to_period("M").dt.to_timestamp()).groupby(["province", "month"])["index"].median().unstack(0)
fig, axes = plt.subplots(4, 4, figsize=(14, 9), sharex=True, sharey=True)
for ax, p in zip(axes.ravel(), order):
    region = summary.loc[p, "region"]
    ax.plot(pm.index, pm[p], lw=1.6, color=REGION_COLOURS[region])
    ax.axhline(100, color=INK2, lw=0.6, ls="--")
    ax.set_title(f"{p} ({region})", fontsize=9, color=INK, loc="left")
    ax.set_ylim(0, 160)
fig.suptitle("Monthly light vs own early-2024 (%), west to east", x=0.01, ha="left", color=INK)
fig.tight_layout(); fig.savefig(FIG / "02_province_small_multiples.png", dpi=150)
""")

md(r"""
## 7 · Recovery after each collapse

For each news date: each region's light from 2 nights before to 10 nights after. Gaps are cloudy nights (under half the region visible). A fast recovery climbs back to its pre-collapse level in a night or two; a slow one stays low for a week.

**Choice:** we compare against each region's level in the **week before** the event (dotted line), not early 2024, because by 2026 "before" was already lower.
""")

code(r"""
fig, axes = plt.subplots(3, 4, figsize=(15, 10.5), sharey=True)
rec_rows = []
for ax, (d, label) in zip(axes.ravel(), NEWS.items()):
    t0 = pd.Timestamp(d)
    for r, colour in REGION_COLOURS.items():
        s = rv[(rv.region == r) & (rv.date >= t0 - pd.Timedelta(days=2)) & (rv.date <= t0 + pd.Timedelta(days=10))]
        before = rv[(rv.region == r) & (rv.date >= t0 - pd.Timedelta(days=9)) & (rv.date < t0)]["index"].median()
        x = (s.date - t0).dt.days
        ax.plot(x, s["index"], color=colour, lw=1.6, marker="o", ms=3, label=r)
        if pd.notna(before):
            ax.axhline(before, color=colour, lw=0.7, ls=":")
        for _, row in s.iterrows():
            rec_rows.append({"event": d, "region": r, "day": (row.date - t0).days,
                             "light %": round(row["index"]), "week before %": None if pd.isna(before) else round(before)})
    ax.axvline(0, color=INK2, lw=0.6)
    ax.set_title(f"{d}\n{label}", fontsize=9, color=INK, loc="left")
    ax.set_xlim(-2.5, 10.5); ax.set_ylim(0, 170)
axes[0, 0].legend(frameon=False, fontsize=8, loc="lower left")
for ax in axes.ravel()[len(NEWS):]:
    ax.set_visible(False)
for ax in axes[-1]:
    ax.set_xlabel("nights after the news date")
fig.suptitle("Recovery after each collapse (dotted = that region's week before)", x=0.01, ha="left", color=INK)
fig.tight_layout(); fig.savefig(FIG / "02_recovery.png", dpi=150)
recovery = pd.DataFrame(rec_rows); recovery.to_csv(DATA / "recovery.csv", index=False)
print(len(recovery), "region-nights plotted")
""")

md(r"""
## What to look at

- **Section 0.** Do the flare dots sit on the oil fields and refineries, not on towns?
- **Section 4 table and pictures.** For Dec 4, 2024 and Sep 10, 2025: does any night from day 0 to day +3 look dark? If all four look normal, check those two dates in the news before we use them.
- **Section 5.** Does the brightest night look like real light on towns, or a glitch?
- **Regions chart.** Did Havana hold up better than the east, or lose as much? (A common claim is that Havana is protected from outages. This tests it, at 1:30 am only.)
- **Province map.** Which provinces have the least light left? Does that match what you've read?
- **Recovery curves.** Which region comes back first after a collapse?

Limits, for any write-up: one snapshot a night at 1:30 am; clouds hide many nights; "100" is early 2024, which already had outages; light is not the same as power (generators, solar and fewer street lamps all move it).
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
out = Path(__file__).resolve().parents[1] / "notebooks" / "02-provinces-and-collapses.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)
