import json
from pathlib import Path
cells = []
def md(s): cells.append({"id": f"c{len(cells):02d}", "cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"id": f"c{len(cells):02d}", "cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md(r"""
# 03 · Let the satellite find the collapses

Notebooks 01 and 02 started from a news list and asked "was it dark?". This one turns it around:

1. **Moonlight:** how bright the moon was over Cuba at each pass, straight from NASA's files.
2. **A flare-proof darkness measure:** how dark the *typical* lit place was each night. A few blazing gas flares can't fake that.
3. **Does the moon move it?** If so, correct for it.
4. **Find the dark nights** on our own: nights far darker than the month around them.
5. **Compare with the news** (`data/news_events.csv`, checked by hand): which collapses the satellite saw, which it couldn't, and dark nights the news list doesn't explain.
6. **The flare test:** do gas flares blaze up when the grid goes down?

**To run:** Archive drive plugged in, `conda activate geo`, cells in order. Section 1 reads one tile per night from the raw files (a few minutes); section 2 reads the nightly files (a minute or two). Both save their results, so a second run is quick.

Judgement calls are marked **Choice:**.
""")

code(r"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import h5py
import matplotlib.pyplot as plt

PROJECT = Path(os.environ.get("CUBA_PROJECT", Path.home() / "cuba-blackouts"))
DATA = PROJECT / "data"
FIG = PROJECT / "figures"
ROOT = Path(os.environ.get("CUBA_ROOT", "/Volumes/Archive/cuba-blackouts"))
RAW = ROOT / "raw" / "VNP46A2"
CLIP = ROOT / "clipped"
REF_START = os.environ.get("CUBA_REF_START", "2024-01-01")
REF_END = os.environ.get("CUBA_REF_END", "2024-09-30")
FIELDS = "HDFEOS/GRIDS/VIIRS_Grid_DNB_2d/Data Fields"

CLEAR_MIN = 0.5        # Choice: at least half of the unit's normal light visible

INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e3e3e3"
UNITS = ["Cuba", "Havana", "West", "Centre", "East"]
REGION_COLOURS = {"Havana": "#257de0", "West": "#f47230", "Centre": "#00b894", "East": "#f2a600"}
plt.rcParams.update({"axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})

prov = gpd.read_file(DATA / "cuba_provinces.geojson")[["shapeName", "geometry"]].rename(columns={"shapeName": "province"})
prov = prov.sort_values("province").reset_index(drop=True)
prov["pid"] = np.arange(1, len(prov) + 1)
pid = np.load(DATA / "province_grid.npy")
land = pid > 0
baseline = np.load(DATA / "baseline_ref.npy")
flare = np.load(DATA / "flare_pixels.npy")              # from notebook 02
gran = pd.read_csv(DATA / "granules.csv", parse_dates=["date"])
news = pd.read_csv(DATA / "news_events.csv", parse_dates=["collapse_date", "first_night_after"])
nights = sorted(gran.date.unique())

print("Archive drive readable:", RAW.exists() and CLIP.exists())
print(len(nights), "nights,", int(flare.sum()), "flare pixels,", len(news), "news events")
""")

md(r"""
## 1 · How bright was the moon?

Every Black Marble file carries `DNB_Lunar_Irradiance`: how much moonlight reached the ground at that pass. We read it from the middle tile (h10v06, central and eastern Cuba) and take the median over Cuba's part of it. NASA records 0.5 when the moon is below the horizon at 1:30 am; we call that 0. A few nights carry junk values in the thousands (probably fill values); those are dropped.
""")

code(r"""
moon_file = DATA / "moon.csv"
if moon_file.exists():
    moon = pd.read_csv(moon_file, parse_dates=["date"])
    print("already done, loaded", moon_file.name)
else:
    R0 = round((30 - 23.4) * 240)            # tile h10v06 runs 30N to 20N, 80W to 70W
    C1 = round((-74 + 80) * 240)
    rows, t0 = [], pd.Timestamp.now()
    mid = gran[gran.tile == "h10v06"]
    for i, r in enumerate(mid.itertuples(), 1):
        f = RAW / r.name
        val = np.nan
        if f.exists():
            with h5py.File(f, "r") as h:
                m = h[FIELDS]["DNB_Lunar_Irradiance"][R0:2400, 0:C1]
            m = m[m != 65535]
            if m.size:
                val = float(np.median(m)) * 0.1          # scale 0.1, nW/cm²
        rows.append({"date": r.date, "moon": val})
        if i % 200 == 0 or i == len(mid):
            print(f"{i}/{len(mid)} files, {(pd.Timestamp.now() - t0).seconds / 60:.1f} min")
    moon = pd.DataFrame(rows)
    moon.to_csv(moon_file, index=False)

# NASA's floor is 0.5 when the moon is down; a few nights carry junk values in the thousands
print("junk values dropped:", int((moon.moon > 1000).sum()))
moon.loc[moon.moon > 1000, "moon"] = np.nan
moon.loc[moon.moon <= 1, "moon"] = 0.0

fig, ax = plt.subplots(figsize=(14, 2.6))
ax.plot(moon.date, moon.moon, lw=0.8, color="#6b6b6b")
ax.set_ylabel("moonlight (nW/cm²)")
ax.set_title("Moonlight over Cuba at each 1:30 am pass (should repeat every ~29.5 days)", color=INK, loc="left")
fig.tight_layout()
print(f"moon below the horizon (0) on {(moon.moon == 0).mean():.0%} of nights")
""")

md(r"""
## 2 · A darkness measure the flares can't fake

Notebook 02 **added up** all the light. One blazing flare could outshine a dark island, which is how 15 March 2025 hid in notebook 01.

**Choice:** this time we ask **how dark the typical lit place was**: the *brightness-weighted median* of each pixel's light compared with its own normal. In plain words: **half of Cuba's normal light comes from places at least this dark that night.** A handful of flares can't move a median. Flare pixels are still left out.

Same measure for Havana, the west, the centre and the east. Then 100 = a typical early-2024 night, as in notebook 02.

The flare pixels get their own number each night (light compared with their normal) for the flare test in section 6.
""")

code(r"""
REGIONS = {"Havana": ["Havana"],
           "West": ["Pinar del Rio", "Artemisa", "Mayabeque", "Isle of Youth"],
           "Centre": ["Matanzas", "Cienfuegos", "Villa Clara", "Sancti Spiritus", "Ciego de Avila", "Camagüey"],
           "East": ["Las Tunas", "Holguín", "Granma", "Santiago de Cuba", "Guantánamo"]}
region_of_pid = np.zeros(len(prov) + 1, dtype="uint8")
for k, (r, ps) in enumerate(REGIONS.items(), 1):
    for p in ps:
        region_of_pid[prov.loc[prov.province == p, "pid"].iloc[0]] = k
region = region_of_pid[pid]                                   # 1..4, 0 = sea

base2d = np.zeros(pid.shape, "float64"); base2d[land] = baseline
use = (base2d >= 1.0) & ~flare
masks = {"Cuba": use, **{r: use & (region == k) for k, r in enumerate(REGIONS, 1)}}
base_all = {u: base2d[m].sum() for u, m in masks.items()}

def weighted_median(x, w):
    o = np.argsort(x); cw = np.cumsum(w[o])
    return x[o][np.searchsorted(cw, cw[-1] / 2)]

dark_file = DATA / "nightly_typical.csv"
if dark_file.exists():
    typ = pd.read_csv(dark_file, parse_dates=["date"])
    print("already done, loaded", dark_file.name)
else:
    rows, t0 = [], pd.Timestamp.now()
    for i, d in enumerate(nights, 1):
        f = CLIP / f"{pd.Timestamp(d).date()}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        rad, good = z["radiance"], np.isin(z["quality"], [0, 1]) & np.isfinite(z["radiance"])
        for u, m in masks.items():
            ok = m & good
            w = base2d[ok]
            rows.append({"date": d, "unit": u, "clear": w.sum() / base_all[u],
                         "typical": weighted_median(rad[ok] / w, w) if ok.sum() > 50 else np.nan})
        okf = flare & good
        rows.append({"date": d, "unit": "flares", "clear": base2d[okf].sum() / base2d[flare].sum(),
                     "typical": rad[okf].sum() / base2d[okf].sum() if okf.any() else np.nan})
        if i % 200 == 0 or i == len(nights):
            print(f"{i}/{len(nights)} nights, {(pd.Timestamp.now() - t0).seconds / 60:.1f} min")
    typ = pd.DataFrame(rows)
    typ.to_csv(dark_file, index=False)

wide = typ.pivot(index="date", columns="unit", values="typical")
clear = typ.pivot(index="date", columns="unit", values="clear")
ref = (wide.index >= REF_START) & (wide.index <= REF_END)
index = pd.DataFrame({u: wide[u] / wide.loc[ref & (clear[u] >= CLEAR_MIN), u].median() * 100 for u in UNITS})
print("typical early-2024 night = 100. Darkest clear nights, whole island:")
index.Cuba[clear.Cuba >= CLEAR_MIN].nsmallest(10).round(0)
""")

md(r"""
## 3 · Does the moon change the reading?

NASA's correction is supposed to remove moonlight, but the pictures in notebook 02 showed a purple haze and stripes on some nights. Test: on **clear early-2024 nights** (before the crisis, so the grid isn't the reason a night is dark), does the reading rise with the moon?

**Choice:** group those nights by moonlight (moon down, then four equal groups), and compare each group's median with the moon-down nights. **Only if some group differs by more than 10%** is every night divided by the factor for its moonlight; smaller differences are within the noise.
""")

code(r"""
m = moon.set_index("date").moon.reindex(index.index)
cal = pd.DataFrame({"moon": m, "v": index.Cuba})[ref & (clear.Cuba >= CLEAR_MIN)].dropna()
up = cal.moon > 0
cal["group"] = "moon down"
cal.loc[up, "group"] = pd.qcut(cal.moon[up], 4, labels=["dim", "medium", "bright", "brightest"]).astype(str)
order = ["moon down", "dim", "medium", "bright", "brightest"]
tab = cal.groupby("group").agg(nights=("v", "size"), moon=("moon", "median"), reading=("v", "median")).reindex(order)
tab["factor"] = tab.reading / tab.loc["moon down", "reading"]
print(tab.round(2).to_string())

# check the same pattern in 2025 (different year, crisis under way, so only the shape matters)
y25 = pd.DataFrame({"moon": m, "v": index.Cuba})[(index.index.year == 2025) & (clear.Cuba >= CLEAR_MIN)].dropna()
y25["group"] = np.where(y25.moon > 0, pd.cut(y25.moon, [0] + list(cal[up].moon.quantile([.25, .5, .75])) + [np.inf],
                                              labels=order[1:]).astype(str), "moon down")
t25 = y25.groupby("group").v.median().reindex(order)
print("\n2025, same groups, reading relative to moon-down:", (t25 / t25["moon down"]).round(2).to_dict())

fig, ax = plt.subplots(figsize=(7, 3.5))
ax.scatter(cal.moon, cal.v, s=8, color="#9dc8f7")
ax.plot(tab.moon, tab.reading, color="#1757ac", lw=2, marker="o")
ax.set_xlabel("moonlight (nW/cm²)"); ax.set_ylabel("typical-place reading (early 2024)")
ax.set_title("Moonlight vs reading, clear early-2024 nights", color=INK, loc="left")
fig.tight_layout(); fig.savefig(FIG / "03_moon_effect.png", dpi=150)
""")

code(r"""
# Apply: divide each night by the factor for its moonlight (straight line between group medians)
xs = np.r_[0, tab.moon.values[1:]]
fs = np.r_[1, tab.factor.values[1:]]
print(f"moon factors: {dict(zip(np.round(xs, 1), np.round(fs, 2)))}")
if np.abs(fs - 1).max() > 0.10:
    factor = pd.Series(np.interp(m.fillna(0), xs, fs), index=m.index)
    adj = index.div(factor, axis=0)
    print(f"moon effect over 10%: corrected; biggest change to any night {((factor - 1).abs().max()):.0%}")
else:
    adj = index.copy()
    print("moon effect is 10% or less in every group: NOT corrected (it would add more noise than it removes)")
adj.to_csv(DATA / "nightly_typical_adjusted.csv")
""")

md(r"""
## 4 · Find the dark nights ourselves

By 2026 an *ordinary* night was already far below early 2024, so "below 50" would flag every night. **Choice:** compare each night with **the month around it** (the median of the clear nights within 15 days either side). A night is **dark** if it's at **60% or less** of its own month, and at least half of Cuba was clear. Dark nights within 2 days of each other count as **one event**.

The 60% line is a judgement. The cell prints how many events you'd get at 50% and 70% too.
""")

code(r"""
DARK = 0.6

def find_events(series, ok, cut):
    s = series[ok].dropna()
    local = s.rolling("31D", center=True, min_periods=8).median()
    rel = (s / local).rename("rel")
    dark = rel[rel <= cut]
    ev, cur = [], []
    for d in dark.index:
        if cur and (d - cur[-1]).days > 2:
            ev.append(cur); cur = []
        cur.append(d)
    if cur:
        ev.append(cur)
    return rel, ev

for cut in [0.5, 0.6, 0.7]:
    print(f"at {cut:.0%} of the month: {len(find_events(adj.Cuba, clear.Cuba >= CLEAR_MIN, cut)[1])} events")

rel, events = find_events(adj.Cuba, clear.Cuba >= CLEAR_MIN, DARK)
reg_rel = {r: (adj[r][clear[r] >= CLEAR_MIN] / adj[r][clear[r] >= CLEAR_MIN].rolling("31D", center=True, min_periods=8).median())
           for r in REGIONS}
ev = pd.DataFrame([{"first dark night": e[0].date(), "last": e[-1].date(), "dark nights": len(e),
                    "darkest night": rel[e].idxmin().date(), "vs its month": round(rel[e].min(), 2),
                    **{r: round(reg_rel[r].get(rel[e].idxmin(), np.nan), 2) for r in REGIONS}} for e in events])
print(f"\n{len(ev)} dark events. Region columns: that region vs its own month, on the darkest night (blank = cloudy there)")
ev
""")

md(r"""
## 5 · Satellite vs news

For each collapse in `news_events.csv`, the **first night after** is the first 1:30 am pass after the collapse began. The satellite **saw it** if a dark night falls within 2 nights of that. Otherwise, judged on the first night: **no file** (no satellite data), **cloudy** (too cloudy to judge), or **not seen** (clear, and not dark).

Then the other way round: dark events that **no news collapse explains**. Those are leads: a collapse the list is missing, a big regional outage, or a problem with the data. Each one needs a news search and a look at its picture.
""")

code(r"""
have = set(pd.Timestamp(d) for d in typ.date.unique())
starts = {pd.Timestamp(e[0]): e for e in events}

def status(first):
    first = pd.Timestamp(first)
    win = [first + pd.Timedelta(days=k) for k in range(3)]
    for s, e in starts.items():
        if any(d in e for d in win):
            return "SEEN", s
    if first not in have:                      # judged on the first night: later nights may already be recovering
        return "no file", None
    if clear.Cuba.get(first, 0) < CLEAR_MIN:
        return "cloudy", None
    return "not seen", None

news[["satellite", "event_start"]] = news.first_night_after.apply(lambda d: pd.Series(status(d)))
print(news[["collapse_date", "reported_time_local", "scope", "first_night_after", "satellite"]].to_string(index=False))
print("\n", news.satellite.value_counts().to_dict())

explained = set(news.event_start.dropna())
ev["news"] = ["yes" if pd.Timestamp(e[0]) in explained else "NO" for e in events]
unexplained = ev[ev.news == "NO"].sort_values("vs its month")       # strongest first
unexplained.to_csv(DATA / "unexplained_dark_events.csv", index=False)
print(f"\n{len(unexplained)} dark events with no news collapse on the list:")
unexplained
""")

code(r"""
# Timeline: every clear night vs its month, dark nights marked, news collapses along the bottom
fig, ax = plt.subplots(figsize=(14, 4.8))
ax.scatter(rel.index, rel * 100, s=5, color="#b6d5f8", zorder=2, label="each clear-enough night")
dk = rel[rel <= DARK]
ax.scatter(dk.index, dk * 100, s=16, color="#1757ac", zorder=3, label=f"dark (≤{DARK:.0%} of its month)")
ax.axhline(100, color=INK2, lw=0.6, ls="--"); ax.axhline(DARK * 100, color=INK2, lw=0.6, ls=":")
marks = {"SEEN": ("^", INK), "cloudy": ("v", INK2), "no file": ("x", INK2), "not seen": ("o", INK2)}
for s, (mk, col) in marks.items():
    sub = news[news.satellite == s]
    ax.scatter(sub.collapse_date, np.full(len(sub), 6), marker=mk, s=36, color=col,
               facecolors=col if mk != "o" else "none", label=f"news collapse: {s}", zorder=4)
ax.set_ylim(0, 180); ax.set_ylabel("night vs the month around it (%)")
ax.set_title("Dark nights found by the satellite, and the news-reported collapses", color=INK, loc="left")
ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
fig.tight_layout(); fig.savefig(FIG / "03_dark_nights_vs_news.png", dpi=150)
""")

code(r"""
# A picture of the strongest unexplained events' darkest nights, next to normal
cmap = plt.get_cmap("magma").copy(); cmap.set_bad("#6b6b6b")
W, N, E, S = -85.0, 23.4, -74.0, 19.75
def draw(ax, img, title):
    shown = np.log10(np.clip(img, 0.3, 300)); shown[~land] = np.log10(0.3)
    ax.imshow(shown, cmap=cmap, vmin=np.log10(0.3), vmax=np.log10(100), extent=(W, E, S, N))
    prov.boundary.plot(ax=ax, color="white", lw=0.2, alpha=0.4)
    ax.set_title(title, color="white", fontsize=9); ax.set_axis_off()

show = unexplained.head(9)                       # the 9 strongest
if len(show):
    fig, axes = plt.subplots((len(show) + 2) // 2, 2, figsize=(14, 2.6 * ((len(show) + 2) // 2)), facecolor="black")
    axes = np.atleast_1d(axes).ravel()
    draw(axes[0], base2d, "Normal (median, Jan to Sep 2024)")
    for ax, (_, r) in zip(axes[1:], show.iterrows()):
        z = np.load(CLIP / f"{r['darkest night']}.npz")
        img = z["radiance"].astype(float); img[~np.isin(z["quality"], [0, 1])] = np.nan
        draw(ax, img, f"{r['darkest night']}: {r['vs its month']:.0%} of its month")
    for ax in axes[len(show) + 1:]:
        ax.set_axis_off()
    fig.tight_layout(); fig.savefig(FIG / "03_unexplained_nights.png", dpi=110, facecolor="black")
""")

md(r"""
## 6 · The flare test

In notebook 02, on 15 March 2025 the gas flares were burning **100 to 1,000 times** their normal brightness while the island was black. The idea: when the grid trips, the gas plants can't send their gas to the power stations, so it's burned off in the flares. **If that's true, flares should blaze on dark nights generally, not just that one.**

**Choice:** only nights when at least 80% of the flare pixels were clear. Compared: dark nights (any event, news or not) vs all other nights.
""")

code(r"""
fl = typ[typ.unit == "flares"].set_index("date")
fl = fl[fl.clear >= 0.8].typical.rename("flare light vs normal")
dark_nights = set(d for e in events for d in e)
g = pd.DataFrame({"flare": fl, "dark": [d in dark_nights for d in fl.index]})
summary = g.groupby("dark").flare.describe(percentiles=[.25, .5, .75])[["count", "25%", "50%", "75%", "max"]]
summary.index = summary.index.map({False: "other nights", True: "dark nights"})
print(summary.round(1).to_string())

fig, ax = plt.subplots(figsize=(7, 4))
for i, (lab, sub) in enumerate([("other nights", g[~g.dark]), ("dark nights", g[g.dark])]):
    x = i + np.random.default_rng(0).uniform(-0.15, 0.15, len(sub))
    ax.scatter(x, sub.flare, s=10 if i else 5, color="#1757ac" if i else "#9dc8f7")
ax.set_yscale("log"); ax.set_xticks([0, 1], ["other nights", "dark nights"])
ax.axhline(1, color=INK2, lw=0.6, ls="--")
ax.set_ylabel("flare light vs their normal (log scale)")
ax.set_title("Do gas flares blaze when the grid goes down?", color=INK, loc="left")
fig.tight_layout(); fig.savefig(FIG / "03_flare_test.png", dpi=150)
""")

md(r"""
## What to look at

- **Section 1:** does the moon line repeat about monthly? (If not, the field is being read wrong.)
- **Section 3:** how big is the moon effect? A factor near 1.0 for every group means moonlight barely matters; 1.2+ for the brightest group means it did inflate some nights. Does 2025 show the same shape?
- **Section 5, news table:** how many collapses were SEEN, how many fall on no-file or cloudy nights, and are there any **not seen** besides Dec 4, 2024 (explained) and May 14, 2026 (east only)?
- **Section 5, unexplained events:** the most interesting list. For each date, search the news (try "apagón" + the date, or the UNE posts) and look at its picture. A real collapse the list missed? A big regional outage? Or a glitch (stripes, odd shapes)?
- **Section 6:** if the dark-night dots sit well above the others, the flare idea holds up. If they're mixed in, 15 March 2025 was a one-off.

Limits, as before: one pass a night at 1:30 am; clouds; and "dark vs its month" finds sudden drops, not the slow slide of 2025 to 2026 (notebook 02 shows that).
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
out = Path(__file__).resolve().parents[1] / "notebooks" / "03-satellite-finds-collapses.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)
