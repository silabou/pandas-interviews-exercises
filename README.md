# Pandas interview training — "dataframe handling"

171 exercises, **12 themes**, with a **gradual difficulty inside each theme** (⭐ warm-up → ⭐⭐ standard → ⭐⭐⭐ advanced → 🔥 hard interview level).
Each theme = one exercises notebook (`..._exercises.ipynb`) + one solutions notebook (`..._solutions.ipynb`, already executed with outputs) + a "Key takeaway" note under each solution.
Everything is verified with **pandas 3.0.x**.

| # | Theme | Ex. | Key content |
|---|---|---|---|
| 00 | Express warm-up | 12 | easy mixed exercises to get back into the rhythm |
| 01 | Creation, inspection, types | 15 | constructors, `dtypes`, `astype`, `read_csv`, alignment, Copy-on-Write |
| 02 | Selection & filtering | 15 | `loc/iloc`, masks, `query`, `idxmax`, per-row lookup |
| 03 | Derived columns | 16 | `assign`, `np.where/select`, `cut/qcut`, `.str/.dt`, `pipe`, runs |
| 04 | NaN & cleaning | 13 | `fillna/ffill/interpolate`, sentinels, mixed dates, outliers |
| 05 | **GroupBy** | 18 | `agg/transform/filter`, top-N, per-group cumulative functions, `Grouper`, rolling z-score |
| 06 | **Merge / join / concat** | 17 | join types, `indicator`, `validate`, anti-join, `merge_asof`, cross |
| 07 | Reshape | 15 | `pivot/melt/stack`, `pivot_table`, `crosstab`, `explode`, `json_normalize` |
| 08 | Time series | 16 | `resample`, `rolling/ewm`, calendars, time zones, lags, drawdown |
| 09 | MultiIndex | 12 | `xs`, `IndexSlice`, `(date, ticker)` panels, `unstack` |
| 10 | **Quant finance** | 17 | returns, Sharpe, beta, portfolios, momentum, IC, neutralization, features/target for a data challenge |
| 11 | Performance & idioms | 11 | vectorization, `category`, native `transform`, pandas 3 pitfalls |
| 12 | **Interview simulations** | 6 | full ~15-minute cases (blotter, cohorts, HR, price cleaning, mini data challenge, intraday bars) |

## How to practice
1. Open an `..._exercises.ipynb` notebook. The first cell imports `datasets.py` (deterministic synthetic data).
2. Time yourself, **without** documentation. Code out loud.
3. Compare with the matching `..._solutions.ipynb`. If you hesitated more than 30 s on a syntax → redo the exercise the next day **from memory**.
4. Exercises marked 🔥 are deliberately harder than what you will be asked in an interview.

## Suggested paths
- **~2 weeks left**: one theme per day in order 01 → 12, redoing the previous day's ⭐⭐⭐/🔥 in the morning.
- **~1 week left**: prioritize 05, 06, 07, 08, 10, 12, then 02-03 as a quick sweep.
- **Final stretch**: 10 then 12 in real conditions (timer).

## Quant data-challenge focus
Theme 10 covers the manipulations typical of a quant data challenge (allocations, 20 past returns, sign of the future return, temporal split, IC, turnover, look-ahead).
Theme 12 (case 5) is a miniature version of it. Focus on: **index alignment, no look-ahead, vectorization, sanity checks**.

## Setup
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```
Run the notebooks from this folder (they `import datasets`).

## Start over
To wipe your answers and get fresh exercise notebooks (solutions are left untouched), from the repo root:
```bash
python _src/build.py reset          # all themes
python _src/build.py reset 05 06    # only some themes
```
Close the notebooks in Jupyter first, otherwise it may overwrite them when saving. With git you can also do `git checkout -- "*_exercises.ipynb"`.

## Regenerating the notebooks
The sources live in `_src/themes/` (one file per theme). From the `_src` folder:
`python build.py verify` runs all solutions; `python build.py build` regenerates the `.ipynb` files (without outputs; re-execute the solutions notebooks to store outputs).
