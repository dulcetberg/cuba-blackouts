# Cuba's Blackouts, Seen From Space

A NASA satellite passes over Cuba every night at about 1:30 am and measures the light coming from the ground. This project reads every one of those nights from January 2024 to November 2026 (983 nights), compares each with a normal night from early 2024, and checks the dark nights against news reports of grid collapses and the power company's daily shortfall figures.

Write-up: https://bergstromgis.com/work/cuba-blackouts.html

| Finding | |
|---|---|
| Island night light, June to October 2026, vs early 2024 | 49% |
| Yearly median, 2024 / 2025 / 2026 | 94% / 86% / 60% |
| Darkest night (March 15, 2025, after the national grid collapsed) | 17% |
| Darkest provinces since June 2026: Ciego de Ávila / Santiago de Cuba | 33% / 33% |
| Havana, 2025 / June to October 2026 | 110% / 53% |
| Grid collapses in the news, seen / not seen / no satellite file / too cloudy | 7 / 3 / 3 / 1 (plus one partial, August 1, 2026) |
| Light vs the power company's evening shortfall, Spearman correlation | -0.55 (655 nights) |
| Light at shortfalls under 1,000 MW / over 2,250 MW | 100% / 45% |

## Data

- **Night lights:** NASA Black Marble VNP46A2 (VIIRS, collection 2), daily, tiles h09v06, h10v06 and h10v07, field `DNB_BRDF-Corrected_NTL`, good-quality and cloud-free pixels only. Downloading needs a free NASA Earthdata account; the token is read from `~/.edl_token`.
- **Provinces:** geoBoundaries, Cuba ADM1.
- **Grid collapses:** dated from news reports; sources for each are in `data/news_events.csv` and `data/unexplained_leads_news.csv`.
- **Power shortfall:** the Unión Eléctrica's daily notes as compiled by [gauthiervasseur/Cuba_FSI](https://github.com/gauthiervasseur/Cuba_FSI). That repo has no license, so its CSV isn't included here. To run notebook 04, put its `daily.csv` in `data/une/`.

The raw satellite files (about 52 GB) aren't in this repo. Notebook 01 downloads them to the folder named by `CUBA_ROOT` (default `/Volumes/Archive/cuba-blackouts`).

## How it works

1. `notebooks/01-island-nightly.ipynb` downloads every night, clips it to Cuba, builds the early-2024 baseline (the median of clear nights, January to September 2024) and an island-wide nightly reading. A few hours the first time.
2. `notebooks/02-provinces-and-collapses.ipynb` finds and removes 41 oil-field gas flare pixels, caps each pixel at twice its normal brightness, and builds the total-light measure by island, region and province, with the news dates and recovery curves.
3. `notebooks/03-satellite-finds-collapses.ipynb` tests the moon's effect (7% at most, not corrected), flags nights below 60% of their 31-night trend, and checks which line up with the news.
4. `notebooks/04-light-vs-shortfall.ipynb` pairs each night with the previous evening's shortfall and tests the relationship, overall and day to day.
5. `make_figures.py` draws the dark figures for the write-up from the saved results.

`.tools/` holds the scripts that generate the notebooks, and `site/` holds the scripts that build the page on bergstromgis.com.

## Caveats

Light is not the same as electricity: homes running on batteries or generators still glow, and a lit street can hide a dark neighborhood. It is one picture a night, so a blackout that starts and ends between passes is invisible. Clouds block the view, especially in summer, and three collapse nights have no satellite file. Early 2024 already had rolling blackouts, so 100% is a struggling grid, not a healthy one. Gas flares grow much brighter on collapse nights, which is why they are removed.

Analysis by Brian Bergstrom.
