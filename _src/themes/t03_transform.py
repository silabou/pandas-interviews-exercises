from build import ex
from themes.common import BASE

FILE = "03_derived_columns_transformations"
TITLE = "03 · Derived columns and transformations"
INTRO = r"""
Create columns, apply vectorized conditions (`np.where`, `np.select`, `where/mask`), discretize
(`cut`/`qcut`), map, use `.str` and `.dt`, chain with `assign`/`pipe`. Golden rule: **vectorize**,
`apply(axis=1)` is the last resort.

Datasets: `emp = ds.employees()`, `orders`, `products`.
"""
SETUP = BASE + r"""

emp = ds.employees()
orders = ds.orders()
products = ds.products()
emp.head()"""

EX = [
    ex(1, "assign: new columns",
       r"""Add to `emp`: `salary_k` = salary in thousands, `tenure_years` = tenure in years at the date
`2024-01-01` (float), without modifying `emp` (use `assign`).""",
       r"""res = emp.assign(
    salary_k=lambda d: d["salary"] / 1000,
    tenure_years=lambda d: (pd.Timestamp("2024-01-01") - d["hire_date"]).dt.days / 365.25,
)
res[["name", "salary_k", "tenure_years"]].head()""",
       "`assign` + lambda = no mutation and chaining possible; the lambda sees the DataFrame **at the current step**."),

    ex(1, "np.where: binary condition",
       r"""Create `level` = `"senior"` if `age >= 40`, otherwise `"junior"`. Count each value.""",
       r"""res = emp.assign(level=np.where(emp["age"] >= 40, "senior", "junior"))
res["level"].value_counts()"""),

    ex(1, "np.select: several conditions",
       r"""Create `band` based on salary: `< 80k` → "low", `80k–120k` → "mid", `>= 120k` → "high". Use `np.select`
with a default value.""",
       r"""s = emp["salary"]
band = np.select([s < 80_000, s < 120_000], ["low", "mid"], default="high")
res = emp.assign(band=band)
res["band"].value_counts()""",
       "`np.select(conditions, choices, default)`: conditions are evaluated **in order**, the first true one wins."),

    ex(1, "map and replace",
       r"""(a) With `map`, create `city_code`: Paris→PAR, London→LDN, NYC→NYC, Hong Kong→HKG.
(b) With `replace`, replace "HR" with "People" in `dept`.
(c) What does `map` do when a key is missing from the dict?""",
       r"""codes = {"Paris": "PAR", "London": "LDN", "NYC": "NYC", "Hong Kong": "HKG"}
a = emp.assign(city_code=emp["city"].map(codes))
b = emp["dept"].replace({"HR": "People"})
print(a["city_code"].isna().sum(), b.unique())
# (c): NaN for missing keys (map); replace leaves unchanged whatever is not in the dict
pd.Series(["Paris", "Rome"]).map(codes)"""),

    ex(1, "clip, round, abs, cumsum",
       r"""```python
s = pd.Series([-3.2, 0.4, 7.9, -0.1, 12.0])
```
(a) Bound `s` between 0 and 10. (b) Round to the integer. (c) Absolute values. (d) Cumulative sum.""",
       r"""s = pd.Series([-3.2, 0.4, 7.9, -0.1, 12.0])
print(s.clip(0, 10).tolist(), s.round().tolist(), s.abs().tolist(), s.cumsum().round(1).tolist())"""),

    ex(2, "cut and qcut",
       r"""(a) Fixed age bands with `pd.cut`: `[0,30)`, `[30,40)`, `[40,50)`, `50+` (explicit labels, `right=False`).
(b) Salary quartiles with `pd.qcut` (labels Q1..Q4). (c) How many employees per age band?""",
       r"""age_bin = pd.cut(emp["age"], bins=[0, 30, 40, 50, np.inf], labels=["<30", "30-39", "40-49", "50+"], right=False)
sal_q = pd.qcut(emp["salary"], 4, labels=["Q1", "Q2", "Q3", "Q4"])
print(sal_q.value_counts().sort_index())
age_bin.value_counts().sort_index()""",
       "`cut` = bounds that **you** choose; `qcut` = bounds computed to get equal counts (quantiles)."),

    ex(2, "where and mask",
       r"""```python
s = pd.Series([5, -2, 8, -7, 3])
```
(a) Keep the positive values, replace the others by 0 (`where`). (b) Replace values > 4 by -1 (`mask`).
(c) On `emp`: set the salary to NaN for `HR`, without touching the rest.""",
       r"""s = pd.Series([5, -2, 8, -7, 3])
a = s.where(s > 0, 0)
b = s.mask(s > 4, -1)
c = emp["salary"].mask(emp["dept"] == "HR")
print(a.tolist(), b.tolist(), c.isna().sum())""",
       "`where(cond, other)`: **keeps** where `cond` is true. `mask` is the opposite."),

    ex(2, ".str accessor",
       r"""On `emp["name"]`: (a) first name (before the space) and last name (after), in two columns;
(b) uppercase initials (e.g. "Alice Martin" → "AM"); (c) name length; (d) names containing exactly two 'a' (case-insensitive).""",
       r"""parts = emp["name"].str.split(" ", expand=True)
parts.columns = ["first", "last"]
initials = emp["name"].str.extract(r"^(\w)\w*\s+(\w)").agg("".join, axis=1).str.upper()
length = emp["name"].str.len()
two_a = emp[emp["name"].str.lower().str.count("a") == 2]["name"]
print(initials.head(3).tolist(), two_a.head(3).tolist())
parts.head()""",
       "`str.split(expand=True)` gives a DataFrame; `str.extract(regex)` returns the captured groups."),

    ex(2, ".dt accessor",
       r"""On `emp["hire_date"]`: hire year, month, day of the week (English name), quarter,
and a boolean "hired on a weekend". How many hires per year?""",
       r"""h = emp["hire_date"]
res = emp.assign(year=h.dt.year, month=h.dt.month, dow=h.dt.day_name(), quarter=h.dt.quarter,
                 weekend=h.dt.dayofweek >= 5)
print(res["weekend"].sum())
res["year"].value_counts().sort_index()"""),

    ex(2, "rank, diff, pct_change, cumulative functions",
       r"""```python
px = pd.Series([100, 102, 101, 105, 103, 108], name="px")
```
(a) absolute change (`diff`), (b) simple return (`pct_change`), (c) log return, (d) running max price (`cummax`),
(e) descending rank of the price (1 = highest).""",
       r"""px = pd.Series([100, 102, 101, 105, 103, 108], name="px")
out = pd.DataFrame({
    "px": px,
    "diff": px.diff(),
    "ret": px.pct_change(),
    "logret": np.log(px / px.shift(1)),      # = np.log(px).diff()
    "cummax": px.cummax(),
    "rank": px.rank(ascending=False).astype(int),
})
out.round(4)"""),

    ex(2, "Percentage of total and normalization",
       r"""On `emp`: (a) share of each salary in the total payroll, (b) z-score of the salary (global),
(c) min-max normalization between 0 and 1.""",
       r"""s = emp["salary"]
share = s / s.sum()
z = (s - s.mean()) / s.std()
mm = (s - s.min()) / (s.max() - s.min())
print(round(share.sum(), 6), round(z.mean(), 6), z.std().round(6), mm.min(), mm.max())"""),

    ex(3, "apply(axis=1) vs vectorization",
       r"""For `orders`, compute the amount `amount = qty * unit_price * (1 - discount)` (missing discount = 0):
first **vectorized** after a merge with `products`, then (for comparison) with
`apply(axis=1)`. Check that both are identical and compare the timing (`%timeit` or `time`).""",
       r"""import time
o = orders.merge(products, on="product_id", how="left")
t0 = time.perf_counter()
vec = o["qty"] * o["unit_price"] * (1 - o["discount"].fillna(0))
t1 = time.perf_counter()
app = o.apply(lambda r: r["qty"] * r["unit_price"] * (1 - (0 if pd.isna(r["discount"]) else r["discount"])), axis=1)
t2 = time.perf_counter()
print("identical:", np.allclose(vec, app), f"| vectorized {t1-t0:.5f}s vs apply {t2-t1:.5f}s")
vec.head()""",
       "`apply(axis=1)` loops in Python row by row: 10 to 1000× slower. Vectorize, or use `np.where`/`np.select`."),

    ex(3, "apply that returns several columns",
       r"""For each department of `emp`, compute in one go with a **single** `groupby(...).apply`: the mean, the median
and the interquartile range of the salary (return a Series inside the `apply`). Compare with the `agg` version.""",
       r"""def stats(g):
    return pd.Series({"mean": g["salary"].mean(), "median": g["salary"].median(),
                      "iqr": g["salary"].quantile(.75) - g["salary"].quantile(.25)})
a = emp.groupby("dept")[["salary"]].apply(stats)
b = emp.groupby("dept")["salary"].agg(mean="mean", median="median", iqr=lambda s: s.quantile(.75) - s.quantile(.25))
print(np.allclose(a, b))
a.round(0)""",
       "When you can use `agg`, prefer it to `apply` (faster, more readable)."),

    ex(3, "Method chaining with pipe",
       r"""Write **a single chain** (no intermediate variable) that, starting from `emp`: keeps employees with a non-missing rating,
adds `bonus = salary * (rating / 10)`, sorts by descending bonus, takes the first 5, keeps only
`name, dept, salary, rating, bonus` (bonus rounded to the integer). Use `pipe` for a custom function
`add_total(df)` that adds `total = salary + bonus`.""",
       r"""def add_total(df):
    return df.assign(total=df["salary"] + df["bonus"])

res = (emp
       .dropna(subset=["rating"])
       .assign(bonus=lambda d: (d["salary"] * d["rating"] / 10).round())
       .pipe(add_total)
       .nlargest(5, "bonus")
       .loc[:, ["name", "dept", "salary", "rating", "bonus", "total"]])
res""",
       "A chain = readable, testable, no hidden state. `pipe(f, *args)` slots your own functions into the chain."),

    ex(3, "Date windows and indicators",
       r"""On `orders`: add `month` (monthly period), `is_q4` (October-December), and `days_since_prev` =
number of days since the **same customer's previous order** (NaN for the first).
Hint: sort by date, then `groupby("customer_id")["order_date"].diff()`.""",
       r"""o = (orders.sort_values(["customer_id", "order_date"])
     .assign(month=lambda d: d["order_date"].dt.to_period("M"),
             is_q4=lambda d: d["order_date"].dt.month >= 10,
             days_since_prev=lambda d: d.groupby("customer_id")["order_date"].diff().dt.days))
o[["customer_id", "order_date", "month", "is_q4", "days_since_prev"]].head(8)""",
       "`groupby(...).diff()/shift()/cumsum()`: \"sequential\" operations **per group**, very frequently asked."),

    ex(4, "Consecutive signs (run-length) without a loop",
       r"""```python
r = pd.Series([0.01, 0.02, -0.01, -0.02, -0.03, 0.01, 0.02, 0.03, 0.01, -0.01])
```
For each day, compute the **length of the current streak** of same-sign returns
(expected: `[1, 2, 1, 2, 3, 1, 2, 3, 4, 1]`). No `for` loop.""",
       r"""r = pd.Series([0.01, 0.02, -0.01, -0.02, -0.03, 0.01, 0.02, 0.03, 0.01, -0.01])
sign = np.sign(r)
grp = (sign != sign.shift()).cumsum()     # run id: incremented at every sign change
run_len = r.groupby(grp).cumcount() + 1
print(run_len.tolist())""",
       "The `(x != x.shift()).cumsum()` pattern identifies consecutive blocks: keep it in mind (drawdowns, regimes, winning streaks)."),
]
