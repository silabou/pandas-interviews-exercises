from build import ex
from themes.common import BASE

FILE = "07_reshape_pivot_melt"
TITLE = "07 · Reshape: pivot, melt, stack/unstack, crosstab"
INTRO = r"""
Moving from the **long** format (one row = one observation: `date, ticker, close`) to the **wide** format (index = date, columns = tickers)
and back. In quant work, the wide format (dates × assets matrix) is the one used for vectorized computations; the long format is for storage/groupby.

Datasets: `long = ds.prices_long()`, `sales`, `emp`.
"""
SETUP = BASE + r"""

long = ds.prices_long(n_days=60)
emp = ds.employees()
orders, products, customers = ds.orders(), ds.products(), ds.customers()
sales = (orders.merge(products, on="product_id").merge(customers, on="customer_id", how="left")
         .assign(amount=lambda d: d["qty"] * d["unit_price"] * (1 - d["discount"].fillna(0))))
long.head()"""

EX = [
    ex(1, "pivot: long → wide",
       r"""Turn `long` into a matrix of closing prices: index = `date`, columns = `ticker`, values = `close`.""",
       r"""wide = long.pivot(index="date", columns="ticker", values="close")
print(wide.shape)
wide.head(3)""",
       "`pivot` requires (index, columns) to be **unique**; otherwise use `pivot_table` (which aggregates)."),

    ex(1, "melt: wide → long",
       r"""Take `wide` (from the previous exercise) and go back to the long format with columns `date, ticker, close`, sorted by ticker then date.""",
       r"""wide = long.pivot(index="date", columns="ticker", values="close")
back = (wide.reset_index().melt(id_vars="date", var_name="ticker", value_name="close")
        .sort_values(["ticker", "date"]).reset_index(drop=True))
orig = long[["date", "ticker", "close"]].sort_values(["ticker", "date"]).reset_index(drop=True)
print(back.equals(orig))
back.head(3)""",
       "Alternative: `wide.stack().rename('close').reset_index()`."),

    ex(1, "pivot_table",
       r"""On `sales`: mean revenue (`amount`) per `category` (rows) and `segment` (columns), with the **totals** (`margins=True`) and NaN replaced by 0.""",
       r"""res = sales.pivot_table(index="category", columns="segment", values="amount", aggfunc="mean", margins=True, fill_value=0).round(1)
res"""),

    ex(1, "crosstab",
       r"""Contingency table of the number of employees by `dept` (rows) × `city` (columns). Then as **row percentages**.""",
       r"""ct = pd.crosstab(emp["dept"], emp["city"])
pct = pd.crosstab(emp["dept"], emp["city"], normalize="index").round(2)
print(ct)
pct""",
       "`crosstab` = counting; `normalize='index'|'columns'|'all'`."),

    ex(2, "stack / unstack",
       r"""(a) Compute the mean salary per (`dept`, `city`) then `unstack` to get the cities as columns. (b) Do a `stack` again to get back to a Series.
(c) Compare the number of rows of `m` and `s`: what happens to the missing combination?""",
       r"""m = emp.groupby(["dept", "city"])["salary"].mean()
u = m.unstack("city")
s = u.stack()                    # pandas 3: NaNs are KEPT (new implementation)
print(len(m), len(s), u.isna().sum().sum())
u.round(0)""",
       "pandas 3: the new `stack` algorithm **keeps** NaNs (before: `dropna=True` by default). Add `.dropna()` if you want to remove them."),

    ex(2, "pivot with several values and flattening",
       r"""From `long`, build a table with index = `date`, MultiIndex columns (`close`, `volume`) × tickers. Then **flatten** the columns into `close_AAPL`, `volume_AAPL`...""",
       r"""p = long.pivot(index="date", columns="ticker", values=["close", "volume"])
p.columns = [f"{v}_{t}" for v, t in p.columns]
print(p.shape)
p.iloc[:3, :6]"""),

    ex(2, "pivot_table with several functions",
       r"""On `emp`: with `dept` as rows and `city` as columns, compute both the **mean** and the **count** of the salary.
Set NaN to 0 and sort the columns to group by city.""",
       r"""res = emp.pivot_table(index="dept", columns="city", values="salary", aggfunc=["mean", "count"], fill_value=0)
res = res.swaplevel(0, 1, axis=1).sort_index(axis=1)
res.round(0)"""),

    ex(2, "explode and split",
       r"""```python
tags = pd.DataFrame({"id": [1, 2, 3], "tags": ["a,b", "b", "a,c,d"]})
```
(a) One row per tag (`split` + `explode`). (b) Number of occurrences per tag. (c) Indicator matrix id × tag (0/1).""",
       r"""tags = pd.DataFrame({"id": [1, 2, 3], "tags": ["a,b", "b", "a,c,d"]})
ex_ = tags.assign(tag=tags["tags"].str.split(",")).explode("tag", ignore_index=True)[["id", "tag"]]
counts = ex_["tag"].value_counts()
ind = pd.crosstab(ex_["id"], ex_["tag"])
print(counts.to_dict())
ind"""),

    ex(2, "get_dummies",
       r"""Encode `dept` and `city` of `emp` as indicator variables (0/1) while keeping `salary`; drop one reference category per variable (`drop_first=True`) and
use the integer type.""",
       r"""X = pd.get_dummies(emp[["salary", "dept", "city"]], columns=["dept", "city"], drop_first=True, dtype=int)
X.head(3)"""),

    ex(3, "Returns matrix from the long format",
       r"""From `long`: (a) the price matrix `wide`, (b) simple daily returns (`pct_change`), (c) the correlation matrix, (d) the most correlated pair of tickers
(off-diagonal).""",
       r"""wide = long.pivot(index="date", columns="ticker", values="close")
rets = wide.pct_change().dropna()
corr = rets.corr()
pairs = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack()   # upper triangle, off-diagonal
print(pairs.idxmax(), round(pairs.max(), 3))
corr.round(2)""",
       "Triangular mask `np.triu(..., k=1)` + `stack`: standard technique for ranking pairs."),

    ex(3, "wide_to_long",
       r"""```python
w = pd.DataFrame({"id": [1, 2], "ret_2022": [0.05, 0.10], "ret_2023": [0.02, -0.03], "vol_2022": [0.2, 0.3], "vol_2023": [0.25, 0.28]})
```
Switch to the long format: columns `id, year, ret, vol`.""",
       r"""w = pd.DataFrame({"id": [1, 2], "ret_2022": [0.05, 0.10], "ret_2023": [0.02, -0.03], "vol_2022": [0.2, 0.3], "vol_2023": [0.25, 0.28]})
res = pd.wide_to_long(w, stubnames=["ret", "vol"], i="id", j="year", sep="_").reset_index()
res""",
       "`wide_to_long` cleanly handles several groups of prefixed columns; `melt` only does one variable at a time."),

    ex(3, "Flattening with a full reindex",
       r"""On `sales`, build the revenue matrix by (month × category) and **make sure all months of 2023 appear** (even without sales, value 0), columns sorted.""",
       r"""m = sales.assign(month=sales["order_date"].dt.to_period("M")).pivot_table(index="month", columns="category", values="amount", aggfunc="sum")
full_idx = pd.period_range("2023-01", "2023-12", freq="M", name="month")
res = m.reindex(full_idx, fill_value=0).sort_index(axis=1).round(0)
print(res.shape)
res"""),

    ex(3, "\"Top 3 per group\" table as columns",
       r"""For each `dept`, return the 3 highest salaries **as columns** `top1`, `top2`, `top3` (one row per dept). Hint: `cumcount` + `pivot`.""",
       r"""t = emp.sort_values(["dept", "salary"], ascending=[True, False]).copy()
t["rank"] = t.groupby("dept").cumcount() + 1
res = t[t["rank"] <= 3].pivot(index="dept", columns="rank", values="salary").add_prefix("top")
res""",
       "`cumcount()` → `pivot` pattern: per-group ranking turned into columns."),

    ex(4, "Transition matrix",
       r"""```python
states = pd.Series(list("AABBBCAABCCCAB"))
```
Compute the **transition matrix**: proportion of going from state `s_t` to state `s_{t+1}` (each row sums to 1). Hint: `crosstab(states[:-1], states[1:])`.""",
       r"""states = pd.Series(list("AABBBCAABCCCAB"))
ct = pd.crosstab(states.iloc[:-1].rename("from").reset_index(drop=True), states.iloc[1:].rename("to").reset_index(drop=True))
trans = ct.div(ct.sum(axis=1), axis=0).round(2)
print(trans.sum(axis=1).tolist())
trans"""),

    ex(4, "Flatten nested data",
       r"""```python
records = [
    {"id": 1, "name": "A", "trades": [{"px": 10, "qty": 5}, {"px": 11, "qty": 2}]},
    {"id": 2, "name": "B", "trades": [{"px": 20, "qty": 1}]},
]
```
Build a DataFrame with one row per trade (`id`, `name`, `px`, `qty`) using `json_normalize`, then compute the weighted average price per `id`.""",
       r"""records = [
    {"id": 1, "name": "A", "trades": [{"px": 10, "qty": 5}, {"px": 11, "qty": 2}]},
    {"id": 2, "name": "B", "trades": [{"px": 20, "qty": 1}]},
]
flat = pd.json_normalize(records, record_path="trades", meta=["id", "name"])
vwap = (flat.assign(pq=flat["px"] * flat["qty"]).groupby("id")[["pq", "qty"]].sum().eval("pq / qty"))
print(vwap.round(3).to_dict())
flat"""),
]
