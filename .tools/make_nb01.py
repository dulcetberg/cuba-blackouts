import json
from pathlib import Path
cells = []
def md(s): cells.append({"id": f"c{len(cells):02d}", "cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"id": f"c{len(cells):02d}", "cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md(r"""
# 01 · Cuba's lights, every night since January 2024

NASA's **Black Marble** product (VNP46A2) measures how much light reaches the VIIRS satellite from every 500 m square of the Earth, every night, at about 1:30 am. When Cuba's grid collapses, the island goes dark, and it shows.

**This notebook:**
1. Gets Cuba's 16 province boundaries.
2. Lists every Black Marble file over Cuba since 2024 (three map tiles per night).
3. Downloads them to the Archive drive (test week first, then everything; a few hours, and it can be resumed).
4. Cuts each night down to Cuba and saves a small copy.
5. Builds a "normal" picture of Cuba's lights from **January to September 2024**.
6. Measures every night against normal and charts it. Grid collapses should show up as sharp drops.

**To run:** Archive drive plugged in, `conda activate geo`, JupyterLab, run the cells in order. The token is read from `~/.edl_token` (never printed).

Judgement calls are marked **Choice:**. They're arguable, not facts.
""")

code(r"""
import os, json, time, urllib.request
from datetime import date, datetime, timedelta
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import h5py
import rasterio.features
from rasterio.transform import from_origin
import matplotlib.pyplot as plt

PROJECT = Path(os.environ.get("CUBA_PROJECT", Path.home() / "cuba-blackouts"))
DATA = PROJECT / "data"
FIG = PROJECT / "figures"
ROOT = Path(os.environ.get("CUBA_ROOT", "/Volumes/Archive/cuba-blackouts"))   # big files live here
RAW = ROOT / "raw" / "VNP46A2"
CLIP = ROOT / "clipped"

START = os.environ.get("CUBA_START", "2024-01-01")
END = os.environ.get("CUBA_END", "2026-12-31")
REF_START = os.environ.get("CUBA_REF_START", "2024-01-01")
REF_END = os.environ.get("CUBA_REF_END", "2024-09-30")
TILES = ["h09v06", "h10v06", "h10v07"]

TOKEN = (Path.home() / ".edl_token").read_text().strip()
for d in [DATA, FIG, RAW, CLIP]:
    d.mkdir(parents=True, exist_ok=True)

print("big files go to:", ROOT, "| writable:", os.access(ROOT, os.W_OK))
print("dates:", START, "to", END, "| reference ('normal'):", REF_START, "to", REF_END)
print("token loaded:", len(TOKEN), "characters")
""")

md(r"""
## 1 · Province boundaries

From **geoBoundaries** (built from OpenStreetMap, open license, the 16 units in use since 2011: 15 provinces plus the Isle of Youth special municipality).
""")

code(r"""
prov_file = DATA / "cuba_provinces.geojson"
if not prov_file.exists():
    H = {"User-Agent": "Mozilla/5.0 (bergstromgis cuba-blackouts)"}
    meta = json.load(urllib.request.urlopen(urllib.request.Request(
        "https://www.geoboundaries.org/api/current/gbOpen/CUB/ADM1/", headers=H), timeout=60))
    raw = urllib.request.urlopen(urllib.request.Request(meta["gjDownloadURL"], headers=H), timeout=120).read()
    prov_file.write_bytes(raw)
prov = gpd.read_file(prov_file)[["shapeName", "geometry"]].rename(columns={"shapeName": "province"})
prov = prov.sort_values("province").reset_index(drop=True)
prov["pid"] = np.arange(1, len(prov) + 1)          # 0 will mean "not Cuba"
print(len(prov), "provinces:", ", ".join(prov.province))
prov.plot(column="province", figsize=(10, 4), edgecolor="white", linewidth=0.4).set_axis_off()
""")

md(r"""
## 2 · Which files exist

NASA's catalogue (CMR) lists every file. Each night needs **three tiles**: h09v06 (west), h10v06 (centre and east), and h10v07 (the southeast coast below 20°N, around Santiago and Cabo Cruz). **Choice:** if NASA reprocessed a file, keep the newest version.
""")

code(r"""
def list_granules(start, end):
    url = ("https://cmr.earthdata.nasa.gov/search/granules.json?short_name=VNP46A2"
           "&bounding_box=-85,19.7,-74,23.4&page_size=2000"
           f"&temporal={start}T00:00:00Z,{end}T23:59:59Z")
    rows, after = [], None
    while True:
        req = urllib.request.Request(url, headers={"CMR-Search-After": after} if after else {})
        with urllib.request.urlopen(req, timeout=120) as r:
            entries = json.load(r)["feed"]["entry"]
            after = r.headers.get("CMR-Search-After")
        for e in entries:
            name = e["producer_granule_id"]               # VNP46A2.A2026257.h10v06.002.2026265101729.h5
            _, adate, tile, _, made, _ = name.split(".")
            if tile not in TILES:
                continue
            href = next(l["href"] for l in e["links"] if l["href"].endswith(".h5") and l["href"].startswith("https"))
            rows.append({"date": datetime.strptime(adate[1:], "%Y%j").date(), "tile": tile,
                         "made": made, "name": name, "url": href})
        if not entries or not after:
            break
    g = pd.DataFrame(rows).sort_values("made").drop_duplicates(["date", "tile"], keep="last")
    return g.sort_values(["date", "tile"]).reset_index(drop=True)

gran = list_granules(START, END)
gran.to_csv(DATA / "granules.csv", index=False)
print(len(gran), "files,", gran.date.nunique(), "nights,", gran.date.min(), "to", gran.date.max())
per_night = gran.groupby("date").tile.count()
print("nights missing a tile:", int((per_night < 3).sum()))
gran.assign(year=pd.to_datetime(gran.date).dt.year).pivot_table(index="year", columns="tile", values="name", aggfunc="count")
""")

md(r"""
## 3 · Download (test week first)

Each file is about 20 MB. The function skips files already on the drive, so if anything stops, just run the cell again.

The test week is **15 to 21 September 2026**, which includes the 18 to 19 September nationwide collapse.
""")

code(r"""
def download(row, tries=3):
    out = RAW / row.name
    if out.exists() and out.stat().st_size > 1_000_000:
        return "skip"
    for attempt in range(tries):
        try:
            req = urllib.request.Request(row.url, headers={"Authorization": "Bearer " + TOKEN})
            with urllib.request.urlopen(req, timeout=300) as r:
                data = r.read()
            tmp = out.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.rename(out)                                 # only complete files get the real name
            return "ok"
        except Exception as e:
            err = str(e).replace(TOKEN, "<token>")
            time.sleep(10 * (attempt + 1))
    return "FAILED " + err

def download_all(g, every=100):
    t0, results = time.time(), []
    for i, row in enumerate(g.itertuples(), 1):
        results.append(download(row))
        if i % every == 0 or i == len(g):
            print(f"{i}/{len(g)} files, {(time.time() - t0) / 60:.1f} min, failed so far: "
                  f"{sum(r.startswith('FAILED') for r in results)}")
    return pd.Series(results, index=g.index)

test = gran[(gran.date >= date(2026, 9, 15)) & (gran.date <= date(2026, 9, 21))]
if test.empty:
    test = gran[gran.date.isin(sorted(gran.date.unique())[:7])]
res = download_all(test, every=7)
print(res.str[:6].value_counts().to_dict())
""")

md(r"""
## 4 · Download everything

About 3,100 files (≈62 GB) to the Archive drive. **This takes a few hours.** Progress prints every 100 files. If it stops (sleep, network, Jupyter restart), run the cell again and it picks up where it left off.
""")

code(r"""
res_all = download_all(gran)
failed = gran[res_all.str.startswith("FAILED")]
print(res_all.str[:6].value_counts().to_dict())
failed[["date", "tile", "name"]].head(20)
""")

md(r"""
## 5 · A grid for Cuba, and which province each pixel is in

Black Marble pixels are 15 arc-seconds (1/240 of a degree, ≈460 m here). Every tile is 10° × 10°, so the three tiles fit together exactly. We cut out a window around Cuba (85°W to 74°W, 19.75°N to 23.4°N) and label each pixel with its province.

**Choice:** a pixel belongs to a province if its **centre** falls inside. Coastal pixels that are mostly sea are left out, which drops a little harbour and seafront light.
""")

code(r"""
RES = 1 / 240
W, N, E, S = -85.0, 23.4, -74.0, 19.75
COL0, ROW0 = round((W + 90) / RES), round((30 - N) / RES)        # offset inside the 3-tile mosaic
NCOL, NROW = round((E - W) / RES), round((N - S) / RES)
TRANSFORM = from_origin(W, N, RES, RES)

pid = rasterio.features.rasterize(zip(prov.geometry, prov.pid), out_shape=(NROW, NCOL),
                                  transform=TRANSFORM, fill=0, dtype="uint8")
np.save(DATA / "province_grid.npy", pid)
counts = pd.Series(pid[pid > 0]).value_counts().rename(dict(zip(prov.pid, prov.province)))
print(f"window {NROW} x {NCOL} pixels, {int((pid > 0).sum()):,} on Cuban land")
counts.sort_values(ascending=False)
""")

md(r"""
## 6 · Cut every night down to Cuba

For each night, the three tiles are stitched into one mosaic and Cuba's window is cut out. Each night is saved as a small `.npz` file on the Archive drive with two layers:

- **radiance**: `DNB_BRDF-Corrected_NTL`, the light measured that night, corrected for moonlight and viewing angle (nW/cm²/sr, stored as decimals; NASA's "no data" value −999.9 becomes blank).
- **quality**: `Mandatory_Quality_Flag` (0 or 1 = good reading, 2 = poor, 255 = no reading). Over Cuba, "no reading" almost always means **cloud**: on a cloudy night a third to all of the island is 255.

**Choice, and the most important one:** we use the **plain** nightly radiance, not the "gap-filled" layer. On cloudy nights the gap-filled layer copies in the last clear value, so a blackout under clouds would look fully lit. Instead, cloudy pixels count as **unknown**, not dark.
""")

code(r"""
FIELDS = "HDFEOS/GRIDS/VIIRS_Grid_DNB_2d/Data Fields"
TILE_POS = {"h09v06": (0, 0), "h10v06": (0, 2400), "h10v07": (2400, 2400)}   # (row, col) in the mosaic

def clip_night(d, rows):
    out = CLIP / f"{d}.npz"
    if out.exists():
        return "skip"
    rad = np.full((4800, 4800), np.nan, dtype="float32")
    qf = np.full((4800, 4800), 255, dtype="uint8")
    have = 0
    for row in rows.itertuples():
        f = RAW / row.name
        if not f.exists():
            continue
        try:
            with h5py.File(f, "r") as h:
                r0, c0 = TILE_POS[row.tile]
                r = h[FIELDS]["DNB_BRDF-Corrected_NTL"][:]
                rad[r0:r0 + 2400, c0:c0 + 2400] = np.where(r < 0, np.nan, r)       # fill is -999.9
                qf[r0:r0 + 2400, c0:c0 + 2400] = h[FIELDS]["Mandatory_Quality_Flag"][:]
                have += 1
        except OSError:
            print("unreadable file, delete it and rerun the download cell:", f.name)
    if have == 0:
        return "none"
    w = (slice(ROW0, ROW0 + NROW), slice(COL0, COL0 + NCOL))
    np.savez_compressed(out, radiance=rad[w], quality=qf[w], tiles=have)
    return "ok"

t0, status = time.time(), {}
nights = list(gran.groupby("date"))
for i, (d, rows) in enumerate(nights, 1):
    status[d] = clip_night(d, rows)
    if i % 100 == 0 or i == len(nights):
        print(f"{i}/{len(nights)} nights, {(time.time() - t0) / 60:.1f} min")
print(pd.Series(status).value_counts().to_dict())
""")

md(r"""
## 7 · What "normal" looks like

**Choice:** "normal" is the **median** light of each pixel over the clear nights from **January to September 2024**. The median ignores the odd outage night, and this is before the October 2024 collapse that began the current crisis. It is not a "healthy grid" baseline. Cuba already had rolling outages (*apagones*) in early 2024, so every percentage below is relative to **early 2024**, not to a working grid.

**Choice:** we only measure **lit** pixels, those with a normal brightness of at least **1 nW/cm²/sr**. Dark countryside is mostly sensor noise and would only blur the signal.
""")

code(r"""
ref_days = [d for d in sorted(gran.date.unique()) if REF_START <= str(d) <= REF_END and (CLIP / f"{d}.npz").exists()]
land = pid > 0

# Pass 1: average clear-night light per pixel, to find which pixels are lit at all
s = np.zeros(land.sum()); n = np.zeros(land.sum())
for d in ref_days:
    z = np.load(CLIP / f"{d}.npz")
    r = z["radiance"][land].astype(float)
    ok = np.isin(z["quality"][land], [0, 1]) & np.isfinite(r)
    s[ok] += r[ok]; n[ok] += 1
cand = (n >= 5) & (s / np.maximum(n, 1) >= 0.5)        # loose filter; the median decides below

# Pass 2: median over clear nights, candidate pixels only (keeps memory small)
stack = np.full((len(ref_days), cand.sum()), np.nan, dtype="float32")
for i, d in enumerate(ref_days):
    z = np.load(CLIP / f"{d}.npz")
    r = z["radiance"][land][cand]
    ok = np.isin(z["quality"][land][cand], [0, 1]) & np.isfinite(r)
    stack[i, ok] = r[ok]
med = np.nanmedian(stack, axis=0)

baseline = np.zeros(land.sum(), dtype="float32")
baseline[np.flatnonzero(cand)] = med
lit = baseline >= 1.0
np.save(DATA / "baseline_ref.npy", baseline)

print(len(ref_days), "reference nights")
print(f"{int(lit.sum()):,} lit pixels ({lit.mean():.1%} of Cuban land), "
      f"total normal light {baseline[lit].sum():,.0f} nW/cm²/sr")
""")

md(r"""
## 8 · Every night against normal

For each night: add up the light from the lit pixels that were **clear** that night, and divide by what those same pixels give off normally. 100% = an ordinary early-2024 night; 10% = nine-tenths of the light is gone.

`clear` is how much of Cuba's normal light could be seen that night (weighted by brightness, so a clear Havana counts for more than a clear field). **Choice:** nights under **40% clear** are left off the chart; too little of the island was visible to say.
""")

code(r"""
rows = []
for d in sorted(gran.date.unique()):
    f = CLIP / f"{d}.npz"
    if not f.exists():
        continue
    z = np.load(f)
    r = z["radiance"][land][lit].astype(float)
    ok = np.isin(z["quality"][land][lit], [0, 1]) & np.isfinite(r)
    b = baseline[lit]
    rows.append({"date": d, "tiles": int(z["tiles"]),
                 "clear": b[ok].sum() / b.sum(),
                 "light_vs_normal": r[ok].sum() / b[ok].sum() if ok.any() else np.nan})
nightly = pd.DataFrame(rows)
nightly["date"] = pd.to_datetime(nightly.date)
nightly.to_csv(DATA / "nightly_island.csv", index=False)
print(len(nightly), "nights;", int((nightly.clear >= 0.4).sum()), "at least 40% clear")
nightly.describe()[["clear", "light_vs_normal"]]
""")

code(r"""
# Dates reported in the news, to check against. Not used in any calculation.
NEWS = {"2024-10-18": "Guiteras trips, nationwide", "2024-11-06": "Hurricane Rafael",
        "2024-12-04": "nationwide", "2025-09-10": "nationwide",
        "2026-03-16": "nationwide", "2026-07-14": "nationwide", "2026-08-02": "nationwide",
        "2026-09-18": "nationwide"}

v = nightly[nightly.clear >= 0.4]
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(v.date, v.light_vs_normal * 100, lw=0.8, color="#33475b")
ax.scatter(v.date, v.light_vs_normal * 100, s=6, color="#33475b")
for d, label in NEWS.items():
    if v.date.min() <= pd.Timestamp(d) <= v.date.max():
        ax.axvline(pd.Timestamp(d), color="#e4572e", lw=0.8, alpha=0.6)
        ax.text(pd.Timestamp(d), 3, " " + label, rotation=90, fontsize=7, color="#e4572e", va="bottom")
ax.axhline(100, color="grey", lw=0.6, ls="--")
ax.set_ylabel("Light vs early-2024 normal (%)")
ax.set_ylim(0, max(140, v.light_vs_normal.max() * 105))
ax.set_title("Cuba's lights, every clear-enough night (VIIRS Black Marble VNP46A2)")
fig.tight_layout(); fig.savefig(FIG / "01_island_nightly.png", dpi=150)

print("Darkest 15 clear-enough nights:")
v.nsmallest(15, "light_vs_normal")[["date", "light_vs_normal", "clear"]].round(3)
""")

md(r"""
## 9 · See it: a normal night next to the darkest one

The darkest night that was **at least 70% clear**, so the picture shows dark land rather than mostly cloud.
""")

code(r"""
def night_image(d):
    z = np.load(CLIP / f"{d}.npz")
    img = z["radiance"].astype(float)
    img[~np.isin(z["quality"], [0, 1])] = np.nan     # cloud/no data = blank
    return img

normal_img = np.zeros(pid.shape, dtype="float32"); normal_img[land] = baseline
clearest = v[v.clear >= 0.7] if (v.clear >= 0.7).any() else v      # a mostly-clear night makes a readable picture
darkest = clearest.nsmallest(1, "light_vs_normal").date.iloc[0].date()

cmap = plt.get_cmap("magma").copy()
cmap.set_bad("#6b6b6b")                     # cloud / no reading = grey, so it can't be mistaken for a blackout
outside = pid == 0                          # sea and other countries stay black even when cloudy

fig, axes = plt.subplots(2, 1, figsize=(14, 7.5), facecolor="black")
for ax, img, title in [(axes[0], normal_img, "Normal (median, Jan to Sep 2024)"),
                       (axes[1], night_image(darkest), f"{darkest} (grey = cloud, no reading)")]:
    shown = np.log10(np.clip(img, 0.3, 300))
    shown[outside] = np.log10(0.3)
    ax.imshow(shown, cmap=cmap, vmin=np.log10(0.3), vmax=np.log10(100),
              extent=(W, E, S, N))
    prov.boundary.plot(ax=ax, color="white", lw=0.2, alpha=0.4)
    ax.set_title(title, color="white"); ax.set_axis_off()
fig.tight_layout(); fig.savefig(FIG / "01_normal_vs_darkest.png", dpi=150, facecolor="black")
""")

md(r"""
## What to look at

- **Do the sharp drops line up with the red news dates?** If the satellite finds a drop the news list doesn't have, or a news date shows no drop, note it. Notebook 02 checks each one.
- **The `clear` column.** Cuba is cloudy, especially in the summer rainy season, so some collapses may fall on nights we can't see.
- **The 1:30 am timing, and what a date means.** VIIRS passes once a night, at about 1:30 am Cuban time, and each file is dated by that pass. So a collapse that starts on the **afternoon of 18 September** first shows up on the **19 September** night. A collapse that starts at 11 am and is fixed by midnight would be invisible.

Next, notebook 02: the same measurement **by province**, a recovery curve for each collapse, and Havana vs the east.
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3 (geo)", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
out = Path.home() / "cuba-blackouts" / "notebooks" / "01-island-nightly.ipynb"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)
