from build import ex
from themes.common import BASE

FILE = "06_merge_join_concat"
TITLE = "06 · Merge, join and concat"
INTRO = r"""
Combining tables: `merge` (SQL joins), `join` (on the index), `concat` (stack/glue), `merge_asof`
(time-based "nearest" join). The classic traps: duplicate keys that **multiply** rows,
keys of different types, suffixes, NaN after a left join, and the indicator for auditing.

Datasets: `customers`, `orders`, `products`, `emp` (manager self-join), `trades`/`quotes` (merge_asof).
"""
SETUP = BASE + r"""

customers, orders, products = ds.customers(), ds.orders(), ds.products()
emp = ds.employees()
trades, quotes = ds.trades_quotes()
print(orders.shape, customers.shape, products.shape)
customers.head(3)"""

EX = [
    ex(1, "Inner join",
       r"""Join `orders` and `customers` on `customer_id` (inner). How many rows before / after? Why the difference?""",
       r"""res = orders.merge(customers, on="customer_id", how="inner")
print(len(orders), "->", len(res))      # we lose the orders whose customer does not exist in customers
res.head(3)"""),

    ex(1, "left / right / outer",
       r"""Do the 3 joins between `orders` and `customers` on `customer_id` and give the number of rows of each.
For the `left` one, how many orders have no `segment` (unknown customer)?""",
       r"""left = orders.merge(customers, on="customer_id", how="left")
right = orders.merge(customers, on="customer_id", how="right")
outer = orders.merge(customers, on="customer_id", how="outer")
print(len(left), len(right), len(outer))
print(left["segment"].isna().sum())"""),

    ex(1, "Different key columns",
       r"""```python
a = pd.DataFrame({"id": [1, 2, 3], "x": ["a", "b", "c"]})
b = pd.DataFrame({"key": [2, 3, 4], "y": [20, 30, 40]})
```
Join `a` and `b` keeping all rows of `a`, without keeping both duplicate key columns.""",
       r"""a = pd.DataFrame({"id": [1, 2, 3], "x": ["a", "b", "c"]})
b = pd.DataFrame({"key": [2, 3, 4], "y": [20, 30, 40]})
a.merge(b, left_on="id", right_on="key", how="left").drop(columns="key")"""),

    ex(1, "concat: stack and glue",
       r"""```python
d1 = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
d2 = pd.DataFrame({"a": [5], "c": [6]})
```
(a) Stack `d1` and `d2` (clean index). (b) Glue them side by side. (c) Stack while keeping the origin via `keys=["d1", "d2"]`.""",
       r"""d1 = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
d2 = pd.DataFrame({"a": [5], "c": [6]})
a = pd.concat([d1, d2], ignore_index=True)       # columns = union; NaN where missing
b = pd.concat([d1, d2], axis=1)
c = pd.concat([d1, d2], keys=["d1", "d2"])
print(b)
c"""),

    ex(2, "Suffixes and conflicting columns",
       r"""```python
q1 = pd.DataFrame({"ticker": ["A", "B"], "px": [10, 20], "vol": [1, 2]})
q2 = pd.DataFrame({"ticker": ["A", "B"], "px": [11, 19], "vol": [3, 4]})
```
Join on `ticker` with the suffixes `_q1` and `_q2`, then compute `px_chg = px_q2 / px_q1 - 1`.""",
       r"""q1 = pd.DataFrame({"ticker": ["A", "B"], "px": [10, 20], "vol": [1, 2]})
q2 = pd.DataFrame({"ticker": ["A", "B"], "px": [11, 19], "vol": [3, 4]})
res = q1.merge(q2, on="ticker", suffixes=("_q1", "_q2")).assign(px_chg=lambda d: d["px_q2"] / d["px_q1"] - 1)
res"""),

    ex(2, "Audit with indicator",
       r"""Join `orders` (left) and `customers` with `indicator=True`. Count the rows per value of `_merge`. Then list the `customer_id`s of orders
that are **absent** from `customers` (anti-join).""",
       r"""m = orders.merge(customers, on="customer_id", how="left", indicator=True)
print(m["_merge"].value_counts())
orphans = m.loc[m["_merge"] == "left_only", "customer_id"].unique()
# anti-join without merge:
orphans2 = orders.loc[~orders["customer_id"].isin(customers["customer_id"]), "customer_id"].unique()
print(sorted(orphans) == sorted(orphans2))
sorted(orphans)""",
       "Anti-join: `~isin` (simple and fast) or `merge(indicator=True)` + `left_only` filter."),

    ex(2, "Index join and join",
       r"""Set `products` index to `product_id`, then add the columns of `products` to `orders` via `orders.join(...)`
(you need to specify `on=`). Compare with `merge`.""",
       r"""p = products.set_index("product_id")
a = orders.join(p, on="product_id")
b = orders.merge(products, on="product_id", how="left")
print(a.equals(b))
a.head(3)"""),

    ex(2, "Multiple keys",
       r"""```python
w = pd.DataFrame({"date": ["d1", "d1", "d2"], "ticker": ["A", "B", "A"], "w": [0.5, 0.5, 1.0]})
r = pd.DataFrame({"date": ["d1", "d1", "d2", "d2"], "ticker": ["A", "B", "A", "B"], "r": [0.01, -0.02, 0.03, 0.0]})
```
Join on (`date`, `ticker`) keeping all rows of `r`; missing weight = 0; compute the contribution `w * r`.""",
       r"""w = pd.DataFrame({"date": ["d1", "d1", "d2"], "ticker": ["A", "B", "A"], "w": [0.5, 0.5, 1.0]})
r = pd.DataFrame({"date": ["d1", "d1", "d2", "d2"], "ticker": ["A", "B", "A", "B"], "r": [0.01, -0.02, 0.03, 0.0]})
res = r.merge(w, on=["date", "ticker"], how="left").fillna({"w": 0}).assign(contrib=lambda d: d["w"] * d["r"])
res"""),

    ex(2, "Trap: row multiplication",
       r"""```python
left = pd.DataFrame({"k": [1, 1, 2], "a": ["x", "y", "z"]})
right = pd.DataFrame({"k": [1, 1, 2], "b": [10, 20, 30]})
```
How many rows does `left.merge(right, on="k")` give? Why? Use `validate="many_to_one"` to **detect** the problem (catch the exception).""",
       r"""left = pd.DataFrame({"k": [1, 1, 2], "a": ["x", "y", "z"]})
right = pd.DataFrame({"k": [1, 1, 2], "b": [10, 20, 30]})
print(len(left.merge(right, on="k")))     # 5: Cartesian product per key (2x2 + 1x1)
try:
    left.merge(right, on="k", validate="many_to_one")
except pd.errors.MergeError as e:
    print("MergeError:", e)""",
       "Always use `validate=` on critical merges: \"one_to_one\", \"one_to_many\", \"many_to_one\"."),

    ex(2, "Self-join: manager's name",
       r"""In `emp`, add the column `manager_name` (name of the person whose `emp_id` = `manager_id`). Employees without a manager stay NaN.""",
       r"""mgr = emp[["emp_id", "name"]].rename(columns={"emp_id": "manager_id", "name": "manager_name"})
res = emp.merge(mgr, on="manager_id", how="left")
print(res["manager_name"].isna().sum())
res[["name", "manager_id", "manager_name"]].head()""",
       "The `manager_id` keys are float (NaN) and `emp_id` is int: the merge works, but always watch the key dtypes."),

    ex(3, "Customers without orders / orders without customers",
       r"""(a) List of customers (from `customers`) who have **never** ordered. (b) For each segment, number of **active** customers (≥ 1 order) vs inactive ones.""",
       r"""a = customers[~customers["customer_id"].isin(orders["customer_id"])]
active = customers["customer_id"].isin(orders["customer_id"])
b = customers.assign(active=active).groupby("segment")["active"].agg(active="sum", total="size")
b["inactive"] = b["total"] - b["active"]
print(len(a))
b"""),

    ex(3, "Last known value: deduplicate after concat",
       r"""```python
old = pd.DataFrame({"id": [1, 2, 3], "val": [10, 20, 30], "asof": "2024-01"})
new = pd.DataFrame({"id": [2, 3, 4], "val": [21, 31, 41], "asof": "2024-02"})
```
Combine both keeping, for each `id`, the most recent row. Then do the same with `combine_first` (priority to `new`) on the `id` index.""",
       r"""old = pd.DataFrame({"id": [1, 2, 3], "val": [10, 20, 30], "asof": "2024-01"})
new = pd.DataFrame({"id": [2, 3, 4], "val": [21, 31, 41], "asof": "2024-02"})
a = (pd.concat([old, new]).sort_values("asof").drop_duplicates("id", keep="last").sort_values("id").reset_index(drop=True))
b = new.set_index("id").combine_first(old.set_index("id")).reset_index()
print(b)
a"""),

    ex(3, "merge_asof: most recent quote before each trade",
       r"""`trades` (timestamped) and `quotes` (timestamped bid/ask). For each trade, fetch the last quote **of the same ticker** at or before
the trade, with a 60-second tolerance. Then compute `slippage = price - (bid + ask) / 2`. (Both tables must be **sorted** on the time key.)""",
       r"""res = pd.merge_asof(trades.sort_values("time"), quotes.sort_values("time"),
                    on="time", by="ticker", tolerance=pd.Timedelta("60s"), direction="backward")
res["slippage"] = res["price"] - (res["bid"] + res["ask"]) / 2
print(res["bid"].isna().sum(), "trades without a recent quote")
res""",
       "`merge_asof` = \"nearest\" join: to align prices/signals/events that are offset in time (and avoid look-ahead with `direction='backward'`)."),

    ex(3, "Interval (bins) join and cross join",
       r"""```python
tiers = pd.DataFrame({"lo": [0, 100, 1000], "hi": [100, 1000, np.inf], "tier": ["small", "mid", "large"]})
amounts = pd.DataFrame({"amt": [20, 150, 999, 5000]})
```
(a) Assign each amount to its tier with `pd.cut` on the bounds of `tiers`. (b) With `merge(how="cross")` then filter `lo <= amt < hi`.""",
       r"""tiers = pd.DataFrame({"lo": [0, 100, 1000], "hi": [100, 1000, np.inf], "tier": ["small", "mid", "large"]})
amounts = pd.DataFrame({"amt": [20, 150, 999, 5000]})
a = amounts.assign(tier=pd.cut(amounts["amt"], bins=[*tiers["lo"], np.inf], right=False, labels=tiers["tier"]))
b = amounts.merge(tiers, how="cross").query("lo <= amt < hi")[["amt", "tier"]].reset_index(drop=True)
print(b)
a"""),

    ex(3, "Compare two DataFrames",
       r"""```python
v1 = pd.DataFrame({"id": [1, 2, 3], "px": [10.0, 20.0, 30.0]}).set_index("id")
v2 = pd.DataFrame({"id": [1, 2, 3], "px": [10.0, 21.0, 30.0]}).set_index("id")
```
Find the rows that differ between the two versions (`compare`), then do it "by hand" with a subtraction.""",
       r"""v1 = pd.DataFrame({"id": [1, 2, 3], "px": [10.0, 20.0, 30.0]}).set_index("id")
v2 = pd.DataFrame({"id": [1, 2, 3], "px": [10.0, 21.0, 30.0]}).set_index("id")
print(v1.compare(v2))
(v2 - v1).loc[lambda d: d["px"] != 0]""",
       "`compare` requires identical indexes/columns; otherwise align first (`align`, `reindex`)."),

    ex(4, "Multi-table pipeline",
       r"""From `orders`, `products`, `customers`: compute the **net revenue per country and category** (amount = qty × unit_price × (1-discount), missing discount = 0),
**excluding** unknown customers, then keep for each country **the most profitable category** with its share of the country's revenue.""",
       r"""full = (orders.merge(products, on="product_id", how="left", validate="many_to_one")
        .merge(customers, on="customer_id", how="inner", validate="many_to_one")
        .assign(amount=lambda d: d["qty"] * d["unit_price"] * (1 - d["discount"].fillna(0))))
ca = full.groupby(["country", "category"], as_index=False)["amount"].sum()
ca["share"] = ca["amount"] / ca.groupby("country")["amount"].transform("sum")
best = ca.loc[ca.groupby("country")["amount"].idxmax()].round(2)
best"""),

    ex(4, "Match two lists with tolerance on several keys",
       r"""We have **orders** and **fills**: for each fill, find the order with the same `ticker` and the same `side` whose time is closest **before**
the fill (5 min tolerance). Build small DataFrames yourself (5 rows each) then use `merge_asof(by=[...])`. Show the unmatched fills.""",
       r"""t0 = pd.Timestamp("2024-03-01 10:00")
orders_ = pd.DataFrame({
    "ts": t0 + pd.to_timedelta([0, 60, 120, 400, 900], unit="s"),
    "ticker": ["A", "A", "B", "A", "B"], "side": ["B", "S", "B", "B", "S"], "order_id": [1, 2, 3, 4, 5]})
fills = pd.DataFrame({
    "ts": t0 + pd.to_timedelta([30, 100, 200, 500, 2000], unit="s"),
    "ticker": ["A", "A", "B", "A", "B"], "side": ["B", "S", "B", "B", "S"], "fill_id": [11, 12, 13, 14, 15]})
res = pd.merge_asof(fills, orders_, on="ts", by=["ticker", "side"], tolerance=pd.Timedelta("5min"), direction="backward")
print(res[res["order_id"].isna()])
res""",
       "`by=` accepts a list of equality keys; the (time) `on` key must be sorted."),
]
