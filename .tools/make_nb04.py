import json
from pathlib import Path
cells = []
def md(s): cells.append({"id": f"c{len(cells):02d}", "cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"id": f"c{len(cells):02d}", "cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md(r"""
# 04 · Does the satellite track the power company's own shortfall?

Every day the Unión Eléctrica (UNE) publishes how many megawatts it **couldn't supply** at the evening peak (the *afectación*). When that number is high, more of the country is switched off in rolling blackouts. If our satellite reading is any good, **bigger shortfalls should mean darker nights.**

**Data:** `data/une/daily.csv`, from the public project [gauthiervasseur/Cuba_FSI](https://github.com/gauthiervasseur/Cuba_FSI): the UNE daily notes as republished by Cubadebate, figures extracted and cross-checked. No license on that repo: we analyse it and credit it, but don't republish the CSV.

1. The shortfall series and how complete it is.
2. Line up each evening's shortfall with **that night's** 1:30 am pass.
3. Over the whole period: more shortfall, less light?
4. **Day to day** (the strong test): on nights when the shortfall is unusually high *for that month*, is the island unusually dark *for that month*?
5. **Havana vs the rest:** does Havana's light respond to the shortfall, or is it spared?

**To run:** `conda activate geo`, cells in order. Everything is read from `data/` (notebooks 02 and 03 must have run). No Archive drive needed.
""")

code(r"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT = Path(os.environ.get("CUBA_PROJECT", Path.home() / "cuba-blackouts"))
DATA = PROJECT / "data"
FIG = PROJECT / "figures"
CLEAR_MIN = 0.5

INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e3e3e3"
REGION_COLOURS = {"Havana": "#257de0", "West": "#f47230", "Centre": "#00b894", "East": "#f2a600"}
plt.rcParams.update({"axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})

light = pd.read_csv(DATA / "nightly_typical_adjusted.csv", parse_dates=["date"]).set_index("date")
typ = pd.read_csv(DATA / "nightly_typical.csv", parse_dates=["date"])
clear = typ.pivot(index="date", columns="unit", values="clear")
news = pd.read_csv(DATA / "news_events.csv", parse_dates=["collapse_date", "first_night_after"])
une_raw = pd.read_csv(DATA / "une" / "daily.csv", parse_dates=["note_date"])
print(len(light), "satellite nights,", len(une_raw), "UNE notes", une_raw.note_date.min().date(), "to", une_raw.note_date.max().date())
""")

md(r"""
## 1 · The shortfall series

Each UNE note (dated day X) reports **yesterday's** peak shortfall (`prev_day_max_affectation_mw`) and the time it happened, and **today's** expected peak demand. So the shortfall belongs to day X − 1.

**Choices:**
- Only regular daily reports, and **only rows the source project did not flag for review** (its checks found a mismatch in those).
- Days the source marks as a **grid collapse** are dropped here: on those days the shortfall figure means something else (the whole grid was down), and notebook 03 already covers collapses.
- We also work out **share of demand switched off** = shortfall ÷ that day's expected peak demand. Demand is higher in summer, so the share is fairer across seasons.
""")

code(r"""
u = une_raw[(une_raw.note_type == "daily_report") & (~une_raw.needs_review.astype(str).str.lower().eq("true"))].copy()
u["day"] = u.note_date - pd.Timedelta(days=1)
short = u[["day", "prev_day_max_affectation_mw", "prev_day_max_affectation_time"]].rename(
    columns={"prev_day_max_affectation_mw": "mw", "prev_day_max_affectation_time": "peak_time"})
demand = u.set_index("note_date").forecast_demand_mw.rename("demand")          # demand forecast for the note's own day
collapse_days = set(u.loc[u.grid_collapse.astype(str).str.lower().eq("true"), "note_date"]) | \
                set(u.loc[u.grid_collapse.astype(str).str.lower().eq("true"), "day"])
sh = short.dropna(subset=["mw"]).drop_duplicates("day").set_index("day").sort_index()
sh["demand"] = demand.reindex(sh.index)
sh["share"] = sh.mw / sh.demand
sh = sh[~sh.index.isin(collapse_days)]
sh = sh[sh.index >= "2024-01-01"]

per_month = sh.groupby(sh.index.to_period("M")).mw.agg(["count", "median", "max"]).astype(int)
print(f"{len(sh)} days with a shortfall figure since Jan 2024 (dropped: flagged rows and collapse days)")
print("peak times seen:", sh.peak_time.dropna().str[:2].value_counts().sort_index().to_dict())
per_month.T
""")

md(r"""
## 2 · Line them up

The evening peak is around 7 to 10 pm; the satellite passes at about **1:30 am the next calendar date**. So shortfall on day X goes with the satellite night dated **X + 1**.

**Choices:** nights at least half clear; and nights within 3 days after a news-reported collapse are **left out**, so this tests rolling blackouts, not collapses.
""")

code(r"""
collapse_nights = set()
for d in news.first_night_after.dropna():
    collapse_nights |= {d + pd.Timedelta(days=k) for k in range(4)}

pairs = sh.copy()
pairs["night"] = pairs.index + pd.Timedelta(days=1)
for unit in ["Cuba", "Havana", "West", "Centre", "East"]:
    v = light[unit].where(clear[unit] >= CLEAR_MIN)
    pairs[unit] = v.reindex(pairs.night).values
pairs = pairs[~pairs.night.isin(collapse_nights)]
both = pairs.dropna(subset=["Cuba"])
print(f"{len(both)} evenings with both a shortfall figure and a clear-enough night after it")
""")

md(r"""
## 3 · The whole period: more shortfall, less light?

Two panels on the same time axis (not one chart with two scales, which can make any two lines look related). Then a scatter of every pair.

**Spearman correlation** (ρ, "rho") measures whether one goes up as the other goes down, without assuming a straight line. −1 = perfectly opposite, 0 = no relation.
""")

code(r"""
mon = both.assign(m=both.night.dt.to_period("M").dt.to_timestamp()).groupby("m")
fig, (a1, a2) = plt.subplots(2, 1, figsize=(14, 6), sharex=True)
a1.plot(mon.Cuba.median().index, mon.Cuba.median().values, color="#1757ac", lw=2, marker="o", ms=3)
a1.set_ylabel("satellite: typical place\n(early 2024 = 100)"); a1.set_ylim(0, 130)
a1.set_title("Cuba's light (top) and the UNE's evening shortfall (bottom), monthly medians", color=INK, loc="left")
a2.plot(mon.mw.median().index, mon.mw.median().values, color="#f47230", lw=2, marker="o", ms=3)
a2.set_ylabel("UNE shortfall at peak (MW)"); a2.set_ylim(0, None)
fig.tight_layout(); fig.savefig(FIG / "04_light_and_shortfall_monthly.png", dpi=150)

rho_mw = both[["mw", "Cuba"]].corr("spearman").iloc[0, 1]
rho_share = both[["share", "Cuba"]].dropna().corr("spearman").iloc[0, 1]
print(f"whole period, every pair: rho = {rho_mw:.2f} (MW), {rho_share:.2f} (share of demand)")
""")

code(r"""
fig, ax = plt.subplots(figsize=(8, 5))
yr_col = {2024: "#cce3fd", 2025: "#6aabf1", 2026: "#1757ac"}
for y, c in yr_col.items():
    s = both[both.night.dt.year == y]
    ax.scatter(s.mw, s.Cuba, s=10, color=c, label=str(y))
bins = pd.cut(both.mw, np.arange(0, both.mw.max() + 250, 250))
g = both.groupby(bins, observed=True).agg(mw=("mw", "median"), light=("Cuba", "median"), n=("Cuba", "size"))
g = g[g.n >= 8]
ax.plot(g.mw, g.light, color=INK, lw=2, marker="o", ms=4, label="median per 250 MW")
ax.set_xlabel("UNE shortfall at the evening peak (MW)"); ax.set_ylabel("satellite that night (early 2024 = 100)")
ax.set_title(f"Every evening and the night after (rho = {rho_mw:.2f})", color=INK, loc="left")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "04_scatter.png", dpi=150)
""")

md(r"""
## 4 · Day to day: the strong test

Section 3 can be fooled: the light and the shortfall both got worse from 2024 to 2026, so they'd look related even if the satellite only caught the slow slide. The real question is whether it catches **which nights** were bad.

**Choice:** compare each night with **its own month** (light ÷ the median of clear nights within 15 days), and each shortfall with **its own month** (MW ÷ the median within 15 days). If the satellite tracks the grid day by day, **an unusually big shortfall should come with an unusually dark night.**
""")

code(r"""
def vs_month(s):
    s = s.dropna().sort_index()
    return s / s.rolling("31D", center=True, min_periods=8).median()

dev = pd.DataFrame(index=both.index)
dev["mw_rel"] = vs_month(sh.mw).reindex(both.index)
for unit in ["Cuba", "Havana", "West", "Centre", "East"]:
    v = light[unit].where(clear[unit] >= CLEAR_MIN)
    dev[unit] = vs_month(v).reindex(both.night).values

rho = {u: dev[["mw_rel", u]].dropna().corr("spearman").iloc[0, 1] for u in ["Cuba", "Havana", "West", "Centre", "East"]}
n = {u: int(dev[["mw_rel", u]].dropna().shape[0]) for u in rho}
print("Day-to-day (both measured against their own month), Spearman rho:")
for u in rho:
    print(f"  {u:7s} rho = {rho[u]:+.2f}   ({n[u]} nights)")

# A rough check that the whole-island number isn't luck: shuffle the shortfall 1,000 times
rng = np.random.default_rng(0)
x = dev[["mw_rel", "Cuba"]].dropna()
null = [pd.Series(rng.permutation(x.mw_rel.values)).corr(pd.Series(x.Cuba.values), method="spearman") for _ in range(1000)]
print(f"\nshuffled shortfall: rho is as strong as {rho['Cuba']:+.2f} in {np.mean(np.abs(null) >= abs(rho['Cuba'])):.1%} of 1,000 shuffles")
""")

md(r"""
## 5 · Havana vs the rest

If Havana is protected in rolling blackouts, **its light should barely move** when the shortfall jumps, while the west, centre and east get darker. The chart groups evenings into five equal groups by how unusual the shortfall was for its month, and shows each region's light (vs its own month) in each group.
""")

code(r"""
dev["group"] = pd.qcut(dev.mw_rel, 5, labels=["much lower", "lower", "usual", "higher", "much higher"])
resp = dev.groupby("group", observed=True)[["Cuba", "Havana", "West", "Centre", "East"]].median() * 100
counts = dev.groupby("group", observed=True).size()
print("Median light vs own month (%), by how unusual that evening's shortfall was:")
print(resp.round(0).assign(evenings=counts).to_string())

fig, ax = plt.subplots(figsize=(9, 4.8))
x = np.arange(len(resp))
ax.plot(x, resp.Cuba, color=INK2, lw=1.2, ls="--", marker="o", ms=3)
ax.text(x[-1] + 0.08, resp.Cuba.iloc[-1] - 0.6, "whole island", color=INK2, fontsize=8, va="top")
for r, c in REGION_COLOURS.items():
    ax.plot(x, resp[r], color=c, lw=2, marker="o", ms=4)
    ax.text(x[-1] + 0.08, resp[r].iloc[-1], r, color=INK, fontsize=9, va="center")
ax.axhline(100, color=INK2, lw=0.6, ls=":")
ax.set_xticks(x, [f"{g}\nshortfall" for g in resp.index])
ax.set_xlim(-0.3, len(x) - 0.3 + 0.9)
ax.set_ylabel("light vs its own month (%)")
ax.set_title("When the shortfall jumps, who goes dark?", color=INK, loc="left")
fig.tight_layout(); fig.savefig(FIG / "04_who_goes_dark.png", dpi=150)
""")

md(r"""
## What to look at

- **Section 1:** how many days are covered, and the gaps (mid-2026 is thinner). Peak times should mostly be 19:00 to 22:00.
- **Section 3:** do the two monthly panels move together (light down when shortfall up)? A whole-period rho around −0.5 or stronger would be clear; but remember the slow slide can fake this.
- **Section 4, the one that matters:** is the whole-island day-to-day rho clearly negative, and does the shuffle test say it's rarely that strong by luck (under 1%)? If yes, the satellite really does see which nights the grid was short, not only the long decline.
- **Section 5:** is Havana's line flatter than the others? If Havana stays near 100% while the west, centre and east drop on high-shortfall evenings, the satellite is showing Havana being spared in rolling blackouts. That's a finding worth stating carefully: one pass at 1:30 am, light is not the same as power.

Limits: the shortfall is the **evening** peak, the satellite sees **1:30 am**, when demand is lower and the cuts may have moved; the UNE figure is the government's own; and the dataset is machine-extracted (cross-checked, flagged rows dropped).
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
out = Path(__file__).resolve().parents[1] / "notebooks" / "04-light-vs-shortfall.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)
