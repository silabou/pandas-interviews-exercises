from build import ex
from themes.common import BASE

FILE = "05_groupby_aggregations"
TITLE = "05 · GroupBy and aggregations"
INTRO = r"""
The **#1** topic of "dataframe handling" interviews. You must master the 4 verbs:
- **`agg`**: reduces each group to a value (one row per group),
- **`transform`**: computes a value per group and **rebroadcasts** it (same shape as the input),
- **`filter`**: keeps/drops entire groups,
- **`apply`**: the Swiss army knife (slow, last resort).

Datasets: `emp`, `sales` (enriched orders: amount, region, product, customer) and `alloc` (daily returns per allocation).
"""
SETUP = BASE + r"""

emp = ds.employees()
orders, customers, products = ds.orders(), ds.customers(), ds.products()
sales = (orders.merge(products, on="product_id").merge(customers, on="customer_id", how="left")
         .assign(amount=lambda d: d["qty"] * d["unit_price"] * (1 - d["discount"].fillna(0))))
alloc = ds.allocations()
sales.head()"""

EX = [
    ex(1, "Basic groupby",
       r"""On `emp`: (a) mean salary per department; (b) number of employees per city; (c) max salary per (dept, city).""",
       r"""a = emp.groupby("dept")["salary"].mean()
b = emp.groupby("city").size()
c = emp.groupby(["dept", "city"])["salary"].max()
print(a.round(0).to_dict())
c.head()"""),

    ex(1, "Several aggregations",
       r"""Per department: min, median, max and standard deviation of the salary, in one go (`agg` with a list), rounded to the integer.""",
       r"""res = emp.groupby("dept")["salary"].agg(["min", "median", "max", "std"]).round(0)
res""",
       "`agg([...])` on a column → columns named after the function."),

    ex(1, "Named aggregation (the syntax to prefer)",
       r"""Per `dept`, build a table with: `n` (number of employees), `avg_salary`, `max_age`, `pct_rated` (share of non-missing `rating`s).""",
       r"""res = emp.groupby("dept").agg(
    n=("emp_id", "size"),
    avg_salary=("salary", "mean"),
    max_age=("age", "max"),
    pct_rated=("rating", lambda s: s.notna().mean()),
).round(2)
res""",
       "`agg(name=(column, function))` directly produces clean column names (no MultiIndex to flatten)."),

    ex(1, "size vs count, as_index, sort",
       r"""(a) What is the difference between `size()` and `count()` in a groupby on `rating`? (b) Get the mean salary per dept
**as a DataFrame** with `dept` as a column (not the index). (c) Sort the result by descending salary.""",
       r"""g = emp.groupby("dept")
print(g.size().to_dict())
print(g["rating"].count().to_dict())    # count ignores NaN
b = emp.groupby("dept", as_index=False)["salary"].mean()
b.sort_values("salary", ascending=False)"""),

    ex(1, "Groupby on two keys + unstack",
       r"""Mean salary per (dept, city), then put the **cities as columns** (cross-table). Replace NaN with 0.""",
       r"""res = emp.groupby(["dept", "city"])["salary"].mean().unstack("city").fillna(0).round(0)
res""",
       "`unstack` pivots an index level into columns; equivalent to a `pivot_table`."),

    ex(2, "transform: rebroadcast a group statistic",
       r"""Add to `emp`: (a) `dept_avg` = mean salary of the department, (b) `vs_dept` = salary / dept mean,
(c) `salary_z` = z-score of the salary **within the department**.""",
       r"""g = emp.groupby("dept")["salary"]
res = emp.assign(
    dept_avg=g.transform("mean"),
    vs_dept=lambda d: d["salary"] / g.transform("mean"),
    salary_z=(emp["salary"] - g.transform("mean")) / g.transform("std"),
)
res[["name", "dept", "salary", "dept_avg", "vs_dept", "salary_z"]].head()""",
       "`transform('mean')` uses an optimized (Cython) implementation — much faster than `transform(lambda s: s.mean())`."),

    ex(2, "filter: keep whole groups",
       r"""Keep only the employees of the departments that have **at least 15 employees** AND a mean salary above 95,000.""",
       r"""res = emp.groupby("dept").filter(lambda g: len(g) >= 15 and g["salary"].mean() > 95_000)
print(res["dept"].unique())
res.shape""",
       "`filter` returns the original rows of the retained groups. Faster alternative: a mask based on `transform('size')`."),

    ex(2, "Top-N per group",
       r"""(a) The 2 highest-paid employees **per department** (with `sort_values` + `head`). (b) Same result with `nlargest` in a groupby.
(c) The rank of the salary within its department (1 = highest).""",
       r"""a = emp.sort_values("salary", ascending=False).groupby("dept").head(2).sort_values(["dept", "salary"], ascending=[True, False])
b = emp.groupby("dept")["salary"].nlargest(2)
c = emp.assign(rank_in_dept=emp.groupby("dept")["salary"].rank(ascending=False, method="first").astype(int))
print(c.sort_values(["dept", "rank_in_dept"])[["dept", "name", "salary", "rank_in_dept"]].head(6))
a[["dept", "name", "salary"]]"""),

    ex(2, "Cumulative functions and lags per group",
       r"""On `alloc` (returns per allocation), for each allocation sorted by date: (a) compounded cumulative return `cum_ret = (1 + ret).cumprod() - 1`,
(b) previous day's return `ret_lag1`, (c) day number (0, 1, 2, ...) within the allocation (`cumcount`).""",
       r"""a = alloc.sort_values(["alloc", "date"]).copy()
g = a.groupby("alloc")
a["cum_ret"] = g["ret"].transform(lambda s: (1 + s).cumprod() - 1)
a["ret_lag1"] = g["ret"].shift(1)
a["day_n"] = g.cumcount()
a[a["alloc"] == "A00"].head(4)""",
       "Always **sort before** `shift/diff/cumsum` per group. `groupby().shift()` does not leak from one group to another."),

    ex(2, "Group by a transformation of the date",
       r"""On `sales`: (a) total revenue per **month** (use `dt.to_period('M')`); (b) revenue per quarter and product category;
(c) the month with the highest revenue.""",
       r"""a = sales.groupby(sales["order_date"].dt.to_period("M"))["amount"].sum()
b = sales.groupby([sales["order_date"].dt.to_period("Q"), "category"])["amount"].sum().unstack()
c = a.idxmax()
print(c)
b.round(0)""",
       "You can pass a **computed Series** to `groupby` (no need to create the column)."),

    ex(2, "Weighted mean per group",
       r"""On `sales`, compute per `category` the **quantity-weighted mean unit price** (`np.average` or sum(price×qty)/sum(qty)).""",
       r"""res = (sales.assign(pq=lambda d: d["unit_price"] * d["qty"])
       .groupby("category")
       .apply(lambda g: g["pq"].sum() / g["qty"].sum(), include_groups=False)
       .rename("wavg_price"))
# version without apply (faster):
fast = sales.assign(pq=sales["unit_price"] * sales["qty"]).groupby("category")[["pq", "qty"]].sum().eval("pq / qty")
print(np.allclose(res, fast))
res""",
       "pandas 3: `groupby.apply` **excludes** the grouping columns. The `sum()` + `eval` version is the fastest."),

    ex(3, "idxmax per group and full row",
       r"""For each `customer_id` in `sales`, return the **most expensive order** (all columns of the row), sorted by descending amount, top 5.""",
       r"""best = sales.loc[sales.groupby("customer_id")["amount"].idxmax()].sort_values("amount", ascending=False).head(5)
best[["customer_id", "order_id", "product_id", "amount"]]""",
       "Without `idxmax`: `sort_values(...).drop_duplicates('customer_id')` does the same thing."),

    ex(3, "Heterogeneous aggregations + flatten the columns",
       r"""Per `category`, apply `{"amount": ["sum", "mean"], "qty": "sum", "order_id": "nunique"}` via a classic dict.
The result has MultiIndex columns: flatten them to `amount_sum`, `amount_mean`, `qty_sum`, `order_id_nunique`.""",
       r"""res = sales.groupby("category").agg({"amount": ["sum", "mean"], "qty": "sum", "order_id": "nunique"})
res.columns = ["_".join(c) if c[1] else c[0] for c in res.columns.to_flat_index()]
res.round(1)""",
       "To avoid this cleanup: named aggregation."),

    ex(3, "Share of the group total (without apply)",
       r"""On `sales`, for each row: `share_in_category` = `amount` / total revenue of its category, and `share_in_month_cat` for (month, category).
Check that the shares of a category sum to 1.""",
       r"""s = sales.assign(month=sales["order_date"].dt.to_period("M"))
s["share_in_category"] = s["amount"] / s.groupby("category")["amount"].transform("sum")
s["share_in_month_cat"] = s["amount"] / s.groupby(["month", "category"])["amount"].transform("sum")
print(s.groupby("category")["share_in_category"].sum().round(6).to_dict())
s[["category", "month", "amount", "share_in_category", "share_in_month_cat"]].head()"""),

    ex(3, "pd.Grouper and frequencies",
       r"""On `sales`: weekly revenue **per category** with `pd.Grouper(key="order_date", freq="W")`. Then the same thing via `set_index` + `groupby` + `resample`.""",
       r"""a = sales.groupby([pd.Grouper(key="order_date", freq="W"), "category"])["amount"].sum().unstack()
b = (sales.set_index("order_date").groupby("category")["amount"].resample("W").sum().unstack(0))
print(np.allclose(a.fillna(0), b.fillna(0)))
a.head()""",
       "`Grouper` = time-based groupby that can be combined with other keys; `resample` after `groupby` for per-group time series."),

    ex(3, "Computed columns via agg (no slow lambda)",
       r"""On `alloc`, compute per allocation: mean return, volatility, **annualized Sharpe ratio** (`mean/std*sqrt(252)`), hit ratio (share of days > 0),
worst day. Rank them by descending Sharpe.""",
       r"""res = alloc.groupby("alloc")["ret"].agg(mean="mean", vol="std", hit=lambda s: (s > 0).mean(), worst="min")
res["sharpe"] = res["mean"] / res["vol"] * np.sqrt(252)
res.sort_values("sharpe", ascending=False).round(4)""",
       "Derive ratios **after** the aggregation: clearer and faster than a complex lambda."),

    ex(4, "Per-group z-score then event detection",
       r"""On `alloc`: for each allocation, compute the z-score of each return relative to the **rolling 20-day past** mean/standard deviation
(excluding the current day, hence `shift(1)`). List the days where |z| > 3, with the number of events per allocation.""",
       r"""a = alloc.sort_values(["alloc", "date"]).copy()
g = a.groupby("alloc")["ret"]
mu = g.transform(lambda s: s.shift(1).rolling(20).mean())
sd = g.transform(lambda s: s.shift(1).rolling(20).std())
a["z"] = (a["ret"] - mu) / sd
events = a[a["z"].abs() > 3]
print(events.groupby("alloc").size())
events[["alloc", "date", "ret", "z"]].head()""",
       "`shift(1)` before `rolling` avoids **look-ahead bias**: the statistic only uses the past."),

    ex(4, "Days since the last event, per group",
       r"""On `alloc`: for each allocation, flag `loss_day = ret < -0.01`, then compute for each row the **number of days since the last loss_day**
(0 on the same day, NaN before the first one). Hint: `where` + `ffill` on the position index.""",
       r"""a = alloc.sort_values(["alloc", "date"]).reset_index(drop=True)
a["loss_day"] = a["ret"] < -0.01
a["pos"] = a.groupby("alloc").cumcount()
last_loss_pos = a["pos"].where(a["loss_day"])                      # position if loss_day, otherwise NaN
a["last_loss_pos"] = last_loss_pos.groupby(a["alloc"]).ffill()      # propagate per allocation
a["days_since_loss"] = a["pos"] - a["last_loss_pos"]
a[a["alloc"] == "A00"][["date", "ret", "loss_day", "days_since_loss"]].head(15)""",
       "\"Last occurrence\" pattern: `where(cond)` + `ffill` (per group) then difference of positions."),
]
