from build import ex
from themes.common import BASE

FILE = "09_multiindex"
TITLE = "09 · MultiIndex (hierarchical indexes)"
INTRO = r"""
A `MultiIndex` shows up as soon as you do a `groupby` on several keys, a `pivot_table`, or a `set_index([...])`.
Knowing how to **create, select (`loc`, `xs`, `IndexSlice`), reorder, aggregate by level and flatten** is essential.
The `(date, ticker)` panel format is the standard for quant data.

Datasets: `panel` (index `(date, ticker)` with `close` and `volume`), `emp`.
"""
SETUP = BASE + r"""

long = ds.prices_long(n_days=40)
panel = long.set_index(["date", "ticker"]).sort_index()
emp = ds.employees()
panel.head()"""

EX = [
    ex(1, "Create a MultiIndex",
       r"""Create a `MultiIndex` in 3 ways: (a) `from_tuples`, (b) `from_product` (2 countries × 2 years), (c) via `set_index` on a DataFrame.
Give `.names`, `.nlevels`, `.levels`.""",
       r"""a = pd.MultiIndex.from_tuples([("FR", 2023), ("FR", 2024), ("UK", 2023)], names=["country", "year"])
b = pd.MultiIndex.from_product([["FR", "UK"], [2023, 2024]], names=["country", "year"])
df = pd.DataFrame({"country": ["FR", "UK"], "year": [2023, 2024], "gdp": [1.0, 2.0]}).set_index(["country", "year"])
print(b.names, b.nlevels, list(b.levels))
df"""),

    ex(1, "Select with loc",
       r"""On `panel`: (a) all rows of the ticker **AAPL**... (careful: it's the 2nd level!); (b) all rows of the date `2022-01-05`;
(c) the exact row (`2022-01-05`, `MSFT`).""",
       r"""b = panel.loc["2022-01-05"]                         # 1st level: a single key is enough
c = panel.loc[("2022-01-05", "MSFT")]
a = panel.xs("AAPL", level="ticker")                # xs to slice on an inner level
print(a.shape, b.shape)
c""",
       "`xs(key, level=...)`: slice on any level. `loc` on the 1st level only needs the key."),

    ex(1, "reset_index, set_index, swaplevel, sort_index",
       r"""(a) Put all levels of `panel` back into columns. (b) Reverse the order of the levels to `(ticker, date)` and sort the index.
(c) Why is `sort_index()` important before slicing?""",
       r"""a = panel.reset_index()
b = panel.swaplevel().sort_index()                  # or panel.reorder_levels(["ticker", "date"])
print(b.index.is_monotonic_increasing)
b.head(3)""",
       "An **unsorted** MultiIndex makes slicing slow and may raise `UnsortedIndexError`/`PerformanceWarning`."),

    ex(2, "IndexSlice: multi-level slicing",
       r"""On `panel` (sorted): (a) all dates of January 2022 for the tickers `["AAPL", "JPM"]`; (b) all dates, tickers from `GS` to `MSFT` inclusive (alphabetical order);
(c) only the `close` column.""",
       r"""idx = pd.IndexSlice
a = panel.loc[idx["2022-01-01":"2022-01-31", ["AAPL", "JPM"]], :]
b = panel.loc[idx[:, "GS":"MSFT"], :]
c = panel.loc[idx[:, ["AAPL", "JPM"]], "close"]
print(len(a), sorted(b.index.get_level_values("ticker").unique()))
a.head(3)"""),

    ex(2, "Aggregation by level",
       r"""On `panel`: (a) total volume per ticker (`groupby(level="ticker")`), (b) mean closing price per date (cross-section), (c) same thing with `.groupby(level=0)`.""",
       r"""a = panel.groupby(level="ticker")["volume"].sum()
b = panel.groupby(level="date")["close"].mean()
c = panel.groupby(level=0)["close"].mean()
print(b.equals(c))
a""",
       "In pandas 3, `df.sum(level=...)` no longer exists: use `groupby(level=...)`."),

    ex(2, "unstack / stack between level and columns",
       r"""(a) `unstack` the `ticker` level to get the tickers as columns (MultiIndex columns `(variable, ticker)`). (b) Keep only `close`. (c) Fold back (`stack`) with the ticker in the index.""",
       r"""wide = panel.unstack("ticker")
close = wide["close"]
back = close.stack().rename("close")
print(wide.columns.nlevels, close.shape, back.index.names)
close.head(3)"""),

    ex(2, "MultiIndex columns: selection and flattening",
       r"""From `wide = panel.unstack("ticker")`: (a) select all `volume` columns, (b) only AAPL's `close`,
(c) flatten the columns into `close_AAPL`, etc.""",
       r"""wide = panel.unstack("ticker")
a = wide["volume"]
b = wide[("close", "AAPL")]
flat = wide.copy()
flat.columns = [f"{v}_{t}" for v, t in flat.columns]
print(a.shape, flat.columns[:3].tolist())
b.head(3)"""),

    ex(2, "Complete a MultiIndex with reindex",
       r"""In `panel`, remove a few rows (e.g. `panel.drop(...)` of 10 random rows, `random_state=0`). Rebuild the **full panel** (Cartesian product dates × tickers) with `reindex`,
then count the missing rows per ticker.""",
       r"""drop_rows = panel.sample(10, random_state=0).index
holey = panel.drop(drop_rows)
full_idx = pd.MultiIndex.from_product([panel.index.levels[0], panel.index.levels[1]], names=panel.index.names)
full = holey.reindex(full_idx)
print(len(holey), len(full))
full["close"].isna().groupby(level="ticker").sum()"""),

    ex(3, "Cross-sectional operations on a panel",
       r"""On `panel`: (a) cross-sectional rank of `close` **per date** (1 = highest), (b) cross-sectional z-score of `volume` per date, (c) the ticker with the best rank
most often (mode).""",
       r"""g = panel.groupby(level="date")
rank = g["close"].rank(ascending=False)
z = (panel["volume"] - g["volume"].transform("mean")) / g["volume"].transform("std")
top = rank.groupby(level="date").idxmin().map(lambda t: t[1]).mode()
print(top.tolist(), z.groupby(level="date").mean().abs().max().round(8))
rank.head(8)"""),

    ex(3, "Panel returns without going wide",
       r"""Compute the daily return `ret` **per ticker** directly in `panel` (in long format, index `(date, ticker)`) with `groupby(level="ticker")`, then the next day's return `fwd_ret`.
Check that the first day of each ticker is NaN (no leak between tickers).""",
       r"""p = panel.copy()
g = p.groupby(level="ticker")["close"]
p["ret"] = g.pct_change()
p["fwd_ret"] = p.groupby(level="ticker")["ret"].shift(-1)
first_day = p.index.get_level_values("date").min()
print(p.loc[first_day, "ret"].isna().all())
p.loc[pd.IndexSlice[:, "AAPL"], :].head(3)""",
       "The panel must be **sorted by (ticker, date)** for `groupby(...).shift` to make sense: here `date` is already increasing within each ticker."),

    ex(3, "Aggregate then keep the structure: transform on a MultiIndex",
       r"""On `emp`, build `x = emp.set_index(["dept", "city"]).sort_index()[["salary"]]`. (a) Add `dept_mean` (mean per `dept`) via `groupby(level="dept").transform`,
(b) the **mean per (dept, city)**, (c) the deviation of each salary from the mean of its `(dept, city)`.""",
       r"""x = emp.set_index(["dept", "city"]).sort_index()[["salary"]]
x["dept_mean"] = x.groupby(level="dept")["salary"].transform("mean")
x["dc_mean"] = x.groupby(level=["dept", "city"])["salary"].transform("mean")
x["dev"] = x["salary"] - x["dc_mean"]
x.head(4).round(0)"""),

    ex(4, "Rebuild a portfolio: weights × returns in a panel",
       r"""In `panel`, add `ret` (daily return per ticker) then **equal** weights per date (`1/N_tickers`). Compute the portfolio's daily return `port = (w * ret).groupby(date).sum()`.
Check that it equals the cross-sectional mean of the returns (`mean` per date). Then build the same result via `unstack` + `mean(axis=1)`.""",
       r"""p = panel.copy()
p["ret"] = p.groupby(level="ticker")["close"].pct_change()
p["w"] = 1 / p.groupby(level="date")["close"].transform("size")
port = (p["w"] * p["ret"]).groupby(level="date").sum(min_count=1)
alt = p["ret"].unstack("ticker").mean(axis=1)
print(np.allclose(port.dropna(), alt.dropna()))
port.dropna().head(3)""",
       "`sum(min_count=1)` prevents the NaNs (1st day) from becoming 0."),
]
