from build import ex
from themes.common import BASE

FILE = "02_selection_filtering"
TITLE = "02 · Selection, indexing and filtering"
INTRO = r"""
`[]`, `.loc`, `.iloc`, boolean masks, `query`, `isin`, `between`, sorting, top-N… It all has to flow
from your fingers without thinking. We also stress the "slightly tricky" cases (one row per group,
per-row lookup, selection by callable).

Dataset: `emp = ds.employees()` (60 employees: dept, city, age, hire_date, salary, rating, manager_id).
"""
SETUP = BASE + r"""

emp = ds.employees()
emp.head()"""

EX = [
    ex(1, "Column(s): Series or DataFrame?",
       r"""(a) Select the `salary` column (get a Series). (b) Select `salary` but as a one-column **DataFrame**.
(c) Select `name`, `dept`, `salary` in that order.""",
       r"""a = emp["salary"]            # Series
b = emp[["salary"]]          # DataFrame
c = emp[["name", "dept", "salary"]]
print(type(a).__name__, type(b).__name__)
c.head()"""),

    ex(1, "iloc vs loc: the bounds",
       r"""(a) The first 5 rows with `iloc`. (b) The rows with index 10 to 14 **inclusive** with `loc`.
(c) The last 3 rows. (d) The cell at row 0, column `salary`, in two ways.""",
       r"""a = emp.iloc[:5]
b = emp.loc[10:14]              # loc: bounds INCLUDED (here the index is 0..59)
c = emp.tail(3)                 # or emp.iloc[-3:]
d1 = emp.loc[0, "salary"]
d2 = emp.iloc[0, emp.columns.get_loc("salary")]
print(d1 == d2, len(b))
b""",
       "`iloc`: upper bound **excluded** (like Python). `loc` with a slice: upper bound **included**."),

    ex(1, "Boolean filters",
       r"""On `emp`: (a) employees of the Quant department with salary > 120,000,
(b) those in Paris **or** London, (c) those **not** in Tech.
Remember the parentheses and `&`, `|`, `~`.""",
       r"""a = emp[(emp["dept"] == "Quant") & (emp["salary"] > 120_000)]
b = emp[(emp["city"] == "Paris") | (emp["city"] == "London")]
c = emp[~(emp["dept"] == "Tech")]
print(len(a), len(b), len(c))
a""",
       "`and`/`or` don't work on Series: always `&`, `|`, `~` with parentheses around each condition."),

    ex(1, "isin, between, str.contains",
       r"""(a) Employees in the cities `["Paris", "NYC"]` with `isin`. (b) Age between 30 and 40 **inclusive** with `between`.
(c) Names that contain `"Martin"`. (d) Names that start with `"A"`.""",
       r"""a = emp[emp["city"].isin(["Paris", "NYC"])]
b = emp[emp["age"].between(30, 40)]
c = emp[emp["name"].str.contains("Martin")]
d = emp[emp["name"].str.startswith("A")]
print(len(a), len(b), len(c), len(d))
c.head()"""),

    ex(1, "Sorting",
       r"""(a) The 5 highest salaries (name, dept, salary). (b) Sort by `dept` ascending then `salary` **descending**.
(c) The 3 lowest salaries with `nsmallest`.""",
       r"""a = emp.nlargest(5, "salary")[["name", "dept", "salary"]]
b = emp.sort_values(["dept", "salary"], ascending=[True, False])
c = emp.nsmallest(3, "salary")[["name", "salary"]]
print(c)
a""",
       "`nlargest(n, col)` is faster and more readable than `sort_values(...).head(n)`."),

    ex(2, "loc with mask and columns + assignment",
       r"""On a copy `x` of `emp`: (a) show `name` and `salary` of the Quants in London.
(b) Raise the salary of **all Risk** employees by 10% with a single `.loc`.
(c) Set `rating = 3.0` where it is missing.""",
       r"""x = emp.copy()
a = x.loc[(x["dept"] == "Quant") & (x["city"] == "London"), ["name", "salary"]]
x["salary"] = x["salary"].astype(float)       # pandas 3: writing floats into an int column raises an error
x.loc[x["dept"] == "Risk", "salary"] *= 1.10
x.loc[x["rating"].isna(), "rating"] = 3.0
print(x["rating"].isna().sum())
a""",
       "In pandas 3, `loc` no longer silently upcasts int -> float: do `astype(float)` first, or assign integers."),

    ex(2, "query",
       r"""Rewrite with `query`: Quant or Tech employees, younger than `max_age` (Python variable = 35),
whose salary exceeds the mean `avg = emp["salary"].mean()`. Use `@` for external variables.""",
       r"""max_age = 35
avg = emp["salary"].mean()
res = emp.query("dept in ['Quant', 'Tech'] and age < @max_age and salary > @avg")
res[["name", "dept", "age", "salary"]]""",
       "`query` is very readable in method chains. Column names with spaces are written with backticks."),

    ex(2, "Column selection by pattern / callable",
       r"""(a) Columns whose name contains `"_"` (`filter`). (b) All columns **except** `name` and `city`.
(c) Only the columns with **no NaN at all**. (d) With `loc` and a callable: rows where `salary > 130000`, columns `name` and `salary`.""",
       r"""a = emp.filter(like="_")
b = emp.drop(columns=["name", "city"])
c = emp.loc[:, emp.notna().all()]
d = emp.loc[lambda d: d["salary"] > 130_000, ["name", "salary"]]
print(a.columns.tolist(), c.columns.tolist())
d.head()"""),

    ex(2, "Row of the max / min",
       r"""(a) What is the full row of the highest-paid employee? (b) What is the **name** of the oldest person?
(c) How many rows have a salary equal to the max?""",
       r"""a = emp.loc[emp["salary"].idxmax()]
b = emp.loc[emp["age"].idxmax(), "name"]
c = (emp["salary"] == emp["salary"].max()).sum()
print(b, c)
a""",
       "`idxmax` returns the index **label** (use `loc`, not `iloc`)."),

    ex(2, "Sample, deduplicate, keep the first k",
       r"""(a) A reproducible sample of 5 rows (`random_state=0`). (b) A single row per `dept` (the first one encountered).
(c) The first 2 employees per department (in DataFrame order).""",
       r"""a = emp.sample(5, random_state=0)
b = emp.drop_duplicates("dept")
c = emp.groupby("dept").head(2)
print(len(b), len(c))
c.sort_values("dept")[["dept", "name"]]"""),

    ex(3, "Compare to a group statistic (no loop)",
       r"""Keep the employees whose salary is **above the mean of their own department**.
Hint: `groupby(...).transform("mean")` returns a Series aligned with `emp`.""",
       r"""dept_mean = emp.groupby("dept")["salary"].transform("mean")
res = emp[emp["salary"] > dept_mean]
print(len(res))
res[["name", "dept", "salary"]].head()""",
       "`transform` = group result **rebroadcast** to the original shape. Know it by heart."),

    ex(3, "Column-by-column comparison with a reference row",
       r"""```python
m = pd.DataFrame(np.random.default_rng(0).normal(size=(6, 4)), columns=list("ABCD"))
```
(a) A boolean mask (DataFrame) that is True when the value is **greater than the median of its column**.
(b) For each row, the **name of the column** where the value is maximal.
(c) Replace all negative values by 0 (with `where` or `clip`).""",
       r"""m = pd.DataFrame(np.random.default_rng(0).normal(size=(6, 4)), columns=list("ABCD"))
mask = m.gt(m.median())          # compares column by column (alignment on the columns)
best_col = m.idxmax(axis=1)
m_pos = m.clip(lower=0)          # equivalent: m.where(m > 0, 0)
print(best_col.tolist())
mask""",
       "`df.gt(series)` aligns the Series on the **columns** by default; add `axis=0` to align on the rows."),

    ex(3, "Per-row lookup: the value of the column named in another column",
       r"""```python
d = pd.DataFrame({"A": [1, 2, 3, 4], "B": [10, 20, 30, 40], "C": [100, 200, 300, 400],
                  "pick": ["B", "A", "C", "B"]})
```
Create `d["value"]` = for each row, the value of the column whose name is in `pick`.
(Expected result: `[10, 2, 300, 40]`). Do it in a vectorized way.""",
       r"""d = pd.DataFrame({"A": [1, 2, 3, 4], "B": [10, 20, 30, 40], "C": [100, 200, 300, 400],
                  "pick": ["B", "A", "C", "B"]})
idx, cols = pd.factorize(d["pick"])
d["value"] = d[cols].to_numpy()[np.arange(len(d)), idx]
# alternative: d["value"] = d.apply(lambda r: r[r["pick"]], axis=1)   (slower)
d""",
       "\"Lookup\" pattern: `factorize` + numpy indexing. The old `DataFrame.lookup` is gone."),

    ex(3, "Keep the max of each context",
       r"""On `emp`: return the employees who have the **maximum salary in their city** (not just one per city
in case of ties). Do it in two ways: (a) with `transform("max")`, (b) with `idxmax` (only one per city).""",
       r"""a = emp[emp["salary"] == emp.groupby("city")["salary"].transform("max")]
b = emp.loc[emp.groupby("city")["salary"].idxmax()]
print(len(a), len(b))
a[["city", "name", "salary"]].sort_values("city")""",
       "`transform('max')` keeps ties; `idxmax` keeps only one."),

    ex(4, "Multi-criteria conditional selection with an intermediate computation",
       r"""We want the employees who meet **all** of these criteria:
- their salary is in the **top 25%** (0.75 quantile) of their own department,
- they were hired **before 2018**,
- their rating is not missing.

Return `name`, `dept`, `salary`, `hire_date`, sorted by `dept` then descending salary.""",
       r"""q75 = emp.groupby("dept")["salary"].transform(lambda s: s.quantile(0.75))
res = (emp[(emp["salary"] >= q75) & (emp["hire_date"] < "2018-01-01") & emp["rating"].notna()]
       .sort_values(["dept", "salary"], ascending=[True, False])
       [["name", "dept", "salary", "hire_date"]])
res""",
       "Comparing a datetime column to an ISO string (`'2018-01-01'`) works directly."),
]
