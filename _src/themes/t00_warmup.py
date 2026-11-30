from build import ex
from themes.common import BASE

FILE = "00_express_warmup"
TITLE = "00 · Express warm-up (45 minutes before the interview)"
INTRO = r"""
12 **easy** exercises, ~1-2 min each, to get back into the rhythm and build confidence. No traps: you already know everything you need.

**Before coding (always, in an interview too):** `df.shape`, `df.dtypes`, `df.head()`, `df.isna().sum()`. And say what you plan to do **out loud**.

Available variables (defined in the first cell):

| Variable | Content |
|---|---|
| `emp` | 60 employees: `dept, city, age, hire_date, salary, rating, manager_id` |
| `orders`, `products`, `customers` | orders, products, customers |
| `sales` | `orders` + `products` + `customers`, with an `amount` column |
| `px` | prices of 8 stocks (dates × tickers) |
| `ret` | daily simple returns (dates × tickers) |
"""
SETUP = BASE + r"""

emp = ds.employees()
orders, customers, products = ds.orders(), ds.customers(), ds.products()
sales = (orders.merge(products, on="product_id").merge(customers, on="customer_id", how="left")
         .assign(amount=lambda d: d["qty"] * d["unit_price"] * (1 - d["discount"].fillna(0))))
px = ds.prices_wide()
ret = px.pct_change().dropna()
emp.head(3)"""

EX = [
    ex(1, "First look",
       r"""**Data: `emp`.** In a few lines, give: the number of rows and columns, the dtypes, the number of missing values per column, and the number of employees per department.""",
       r"""print(emp.shape)
print(emp.dtypes)
print(emp.isna().sum())
emp["dept"].value_counts()"""),

    ex(1, "Filter and sort",
       r"""**Data: `emp`.** Employees of the `Quant` department earning more than 120,000, keeping only `name`, `city`, `salary`, sorted by descending salary.""",
       r"""res = (emp[(emp["dept"] == "Quant") & (emp["salary"] > 120_000)]
       [["name", "city", "salary"]]
       .sort_values("salary", ascending=False))
res"""),

    ex(1, "New column with a condition",
       r"""**Data: `emp`.** Add a `level` column equal to `"senior"` if `age >= 40`, otherwise `"junior"` (without modifying `emp`), then count each value.""",
       r"""res = emp.assign(level=np.where(emp["age"] >= 40, "senior", "junior"))
res["level"].value_counts()"""),

    ex(1, "groupby: named aggregation",
       r"""**Data: `emp`.** Per department: the number of employees (`n`), the mean salary (`avg_salary`) and the maximum salary (`max_salary`). Sort by descending mean salary.""",
       r"""res = (emp.groupby("dept")
          .agg(n=("emp_id", "size"), avg_salary=("salary", "mean"), max_salary=("salary", "max"))
          .sort_values("avg_salary", ascending=False)
          .round(0))
res"""),

    ex(2, "transform: compare to your own group",
       r"""**Data: `emp`.** How many employees earn **more than the mean of their own department**? Also show these employees (name, department, salary).""",
       r"""dept_mean = emp.groupby("dept")["salary"].transform("mean")
above = emp[emp["salary"] > dept_mean]
print(len(above))
above[["name", "dept", "salary"]].head()"""),

    ex(2, "merge and revenue",
       r"""**Data: `orders` and `products`.** Join the orders to the products (`left`, on `product_id`), compute `amount = qty * unit_price`, then the total revenue per `category`.
Check that the number of rows did not change after the join.""",
       r"""m = orders.merge(products, on="product_id", how="left")
print(len(orders), len(m))                 # unchanged: no duplicate key in products
m = m.assign(amount=m["qty"] * m["unit_price"])
m.groupby("category")["amount"].sum().round(0)"""),

    ex(2, "Anti-join: unknown customers",
       r"""**Data: `orders` and `customers`.** How many orders belong to a `customer_id` that is **absent** from the `customers` table? Also give the list of these `customer_id`s.""",
       r"""unknown = ~orders["customer_id"].isin(customers["customer_id"])
print(unknown.sum())
sorted(orders.loc[unknown, "customer_id"].unique())"""),

    ex(2, "pivot_table",
       r"""**Data: `sales`.** A table with **categories as rows**, **customer segments as columns**, and the **total revenue** (`amount`) in the cells; empty cells set to 0, rounded to the integer.""",
       r"""res = sales.pivot_table(index="category", columns="segment", values="amount", aggfunc="sum", fill_value=0).round(0)
res"""),

    ex(1, "Time series: returns and moving average",
       r"""**Data: `px`.** For `AAPL`: (a) the daily returns (`pct_change`), (b) the 20-day moving average of prices, (c) the last price of each month (`resample("ME")`).""",
       r"""p = px["AAPL"]
r = p.pct_change()
ma20 = p.rolling(20).mean()
monthly = p.resample("ME").last()
print(r.dropna().head(3).round(4).tolist())
monthly.head(3)"""),

    ex(2, "Equal-weight portfolio: vol, Sharpe, drawdown",
       r"""**Data: `ret`.** Daily return of the equal-weight portfolio (`ret.mean(axis=1)`), then its **annualized volatility**, its **annualized Sharpe** (rf = 0) and its **max drawdown**.""",
       r"""port = ret.mean(axis=1)
vol = port.std() * np.sqrt(252)
sharpe = port.mean() / port.std() * np.sqrt(252)
nav = (1 + port).cumprod()
max_dd = (nav / nav.cummax() - 1).min()
print(f"vol {vol:.3f} | sharpe {sharpe:.2f} | max drawdown {max_dd:.3f}")"""),

    ex(2, "Cross-sectional z-score (per date)",
       r"""**Data: `ret`.** For each **date**, center and scale the returns **across the 8 tickers** (row mean, row standard deviation). Check that each row's mean is ≈ 0.
Beware of alignment: use `sub` / `div` with `axis=0`.""",
       r"""z = ret.sub(ret.mean(axis=1), axis=0).div(ret.std(axis=1), axis=0)
print(z.mean(axis=1).abs().max().round(10), z.std(axis=1).round(6).unique())
z.head(3).round(2)"""),

    ex(2, "Target without look-ahead",
       r"""**Data: `ret`.** For `AAPL`, build the **target** `y = 1` if the **next day's** return is positive, otherwise 0, and the **signal** `x` = the day's return. Give the share of `y = 1` and the accuracy of the rule "predict `y = 1` if `x > 0`".
Remember to drop the last row (the next day does not exist).""",
       r"""r = ret["AAPL"]
y = (r.shift(-1) > 0).where(r.shift(-1).notna())      # NaN on the last row
d = pd.DataFrame({"x": r, "y": y}).dropna()
acc = ((d["x"] > 0) == d["y"].astype(bool)).mean()
print(f"y=1: {d['y'].mean():.3f} | rule accuracy: {acc:.3f}")""",
       "On nearly random returns you get ≈ 50%: that is normal. A 70% score should make you look for an information leak."),
]
