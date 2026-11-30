from build import ex
from themes.common import BASE

FILE = "01_creation_inspection_types"
TITLE = "01 · Creation, inspection and types"
INTRO = r"""
Goal: be **instantly** comfortable creating a DataFrame, inspecting it, understanding its types
and reshaping it (rename, reorder, convert). It's the basics, but this is where the seconds that
matter in an interview get lost.

Datasets: `ds.employees()` (HR table), small hand-made objects.
"""
SETUP = BASE + r"""

emp = ds.employees()
emp.head()"""

EX = [
    ex(1, "Create a DataFrame from a dict",
       r"""Create the following DataFrame `df` from a dictionary, with index `['a', 'b', 'c']`:

| | ticker | price | qty |
|---|---|---|---|
| a | AAPL | 190.5 | 10 |
| b | MSFT | 410.2 | 5 |
| c | JPM  | 195.0 | 8 |

Then print `df.dtypes`.""",
       r"""df = pd.DataFrame(
    {"ticker": ["AAPL", "MSFT", "JPM"], "price": [190.5, 410.2, 195.0], "qty": [10, 5, 8]},
    index=["a", "b", "c"],
)
print(df.dtypes)
df""",
       "In pandas 3, strings have the `str` dtype (no longer `object`)."),

    ex(1, "Create from a list of lists / of dicts",
       r"""Create the **same** DataFrame as the previous exercise in two other ways:
1. from a list of lists (with `columns=` and `index=`),
2. from a list of dictionaries (one dict per row).

Check that they are equal with `df1.equals(df2)`.""",
       r"""rows = [["AAPL", 190.5, 10], ["MSFT", 410.2, 5], ["JPM", 195.0, 8]]
df1 = pd.DataFrame(rows, columns=["ticker", "price", "qty"], index=list("abc"))

recs = [{"ticker": "AAPL", "price": 190.5, "qty": 10},
        {"ticker": "MSFT", "price": 410.2, "qty": 5},
        {"ticker": "JPM", "price": 195.0, "qty": 8}]
df2 = pd.DataFrame(recs, index=list("abc"))
df1.equals(df2)"""),

    ex(1, "First look at a DataFrame",
       r"""On `emp`: give (a) the number of rows and columns, (b) the column types,
(c) the number of missing values per column, (d) a statistical summary of the numeric columns.""",
       r"""print(emp.shape)
print(emp.dtypes)
print(emp.isna().sum())
emp.describe()""",
       "`emp.info()` also gives dtypes + non-null counts at a glance. `describe(include='all')` mixes numeric and categorical."),

    ex(1, "value_counts and nunique",
       r"""On `emp`: (a) how many distinct departments? (b) how many employees per department
(largest to smallest)? (c) the same as a **proportion**?""",
       r"""print(emp["dept"].nunique())
print(emp["dept"].value_counts())
emp["dept"].value_counts(normalize=True).round(3)"""),

    ex(1, "Series arithmetic and alignment",
       r"""You are given two Series of PnL per strategy on two desks:

```python
a = pd.Series({"S1": 1.0, "S2": 2.0, "S3": 3.0})
b = pd.Series({"S2": 10.0, "S3": 20.0, "S4": 40.0})
```
Compute `a + b`. What happens for S1 and S4? Redo the sum treating missing entries as 0.""",
       r"""a = pd.Series({"S1": 1.0, "S2": 2.0, "S3": 3.0})
b = pd.Series({"S2": 10.0, "S3": 20.0, "S4": 40.0})
print(a + b)             # alignment on the index -> NaN for S1 and S4
a.add(b, fill_value=0)   # NaN avoided""",
       "pandas **always aligns on the indexes** before any operation. Bug source #1 (and interview question #1)."),

    ex(2, "Rename, reorder, change index",
       r"""On a copy of `emp`: (a) rename `emp_id` to `id` and `hire_date` to `hired`,
(b) set `id` as the index, (c) put the `salary` column in **first** position,
(d) sort by descending index.""",
       r"""x = (emp.rename(columns={"emp_id": "id", "hire_date": "hired"})
        .set_index("id"))
cols = ["salary"] + [c for c in x.columns if c != "salary"]
x = x[cols].sort_index(ascending=False)
x.head()""",
       "`set_index` / `reset_index` are reflexes: `reset_index(drop=True)` to start again from a clean index."),

    ex(2, "Type conversions",
       r"""You read a file where everything is text:

```python
raw = pd.DataFrame({
    "price": ["1,200.5", "980", "1,050.25"],
    "qty":   ["10", "20", "30"],
    "date":  ["2024-01-05", "2024-01-06", "2024-01-07"],
    "side":  ["buy", "sell", "buy"],
})
```
Convert: `price` to float (beware of the thousands separators), `qty` to integer,
`date` to datetime, `side` to `category`. Print the dtypes.""",
       r"""raw = pd.DataFrame({
    "price": ["1,200.5", "980", "1,050.25"],
    "qty":   ["10", "20", "30"],
    "date":  ["2024-01-05", "2024-01-06", "2024-01-07"],
    "side":  ["buy", "sell", "buy"],
})
clean = raw.assign(
    price=lambda d: d["price"].str.replace(",", "").astype(float),
    qty=lambda d: d["qty"].astype(int),
    date=lambda d: pd.to_datetime(d["date"]),
    side=lambda d: d["side"].astype("category"),
)
print(clean.dtypes)
clean"""),

    ex(2, "select_dtypes and memory",
       r"""On `emp`: (a) list only the numeric columns, (b) compute the total memory usage in bytes
(`deep=True`), (c) convert `dept` and `city` to `category` and compare the memory usage.""",
       r"""num_cols = emp.select_dtypes("number").columns.tolist()
print(num_cols)
before = emp.memory_usage(deep=True).sum()
emp2 = emp.astype({"dept": "category", "city": "category"})
after = emp2.memory_usage(deep=True).sum()
print(before, after)
emp2.dtypes""",
       "`category` shines when there are few distinct values for many rows (tickers, countries, sides)."),

    ex(2, "Reading a CSV properly",
       r"""The text below simulates a CSV file. Load it with `pd.read_csv` by:
- parsing `date` as datetime,
- using `date` as the index,
- treating `-` and `NA` as missing,
- keeping only the columns `date`, `ticker`, `close`.

```python
from io import StringIO
txt = '''date,ticker,close,comment
2024-01-02,AAPL,185.6,ok
2024-01-03,AAPL,-,missing
2024-01-04,AAPL,181.9,ok
2024-01-05,AAPL,NA,missing
'''
```""",
       r"""from io import StringIO
txt = '''date,ticker,close,comment
2024-01-02,AAPL,185.6,ok
2024-01-03,AAPL,-,missing
2024-01-04,AAPL,181.9,ok
2024-01-05,AAPL,NA,missing
'''
px = pd.read_csv(StringIO(txt), usecols=["date", "ticker", "close"], parse_dates=["date"],
                 index_col="date", na_values=["-", "NA"])
print(px.dtypes)
px""",
       "`dtype=`, `usecols=`, `nrows=`, `chunksize=`: the 4 parameters to know for big files."),

    ex(2, "Nullable dtypes",
       r"""`s = pd.Series([1, 2, None, 4])` has dtype float64 (because of the NaN).
Convert it to integers **with** a missing value (type `Int64`), then compute its sum and check `s.isna().sum()`.""",
       r"""s = pd.Series([1, 2, None, 4])
print(s.dtype)
s2 = s.astype("Int64")
print(s2.dtype, s2.sum(), s2.isna().sum())
s2""",
       "Nullable types: `Int64`, `Float64`, `boolean`, `string`. Useful when you don't want an integer to become a float."),

    ex(2, "Duplicates and uniqueness",
       r"""```python
d = pd.DataFrame({"k": ["a", "b", "a", "c", "b", "a"], "v": [1, 2, 1, 3, 5, 9]})
```
(a) How many rows are **exact** duplicates? (b) drop them keeping the first,
(c) keep a single row per `k` (the **last** one), (d) list the values of `k` that appear several times.""",
       r"""d = pd.DataFrame({"k": ["a", "b", "a", "c", "b", "a"], "v": [1, 2, 1, 3, 5, 9]})
print(d.duplicated().sum())
print(d.drop_duplicates())
print(d.drop_duplicates(subset="k", keep="last"))
d.loc[d["k"].duplicated(keep=False), "k"].unique()"""),

    ex(3, "Build a date-indexed DataFrame of random returns",
       r"""Create `rets`: 10 business days starting 2024-01-01, 3 columns `["A", "B", "C"]`, returns
~ N(0, 1%) with `np.random.default_rng(42)`. Then (a) convert to a dict of lists with `to_dict("list")`,
(b) to a list of records, (c) to a numpy array.""",
       r"""rng = np.random.default_rng(42)
rets = pd.DataFrame(rng.normal(0, 0.01, (10, 3)),
                    index=pd.bdate_range("2024-01-01", periods=10, name="date"),
                    columns=list("ABC"))
print(rets.to_dict("list").keys())
print(rets.reset_index().to_dict("records")[0])
print(rets.to_numpy().shape)
rets.head()""",
       "`bdate_range` = business days. `.to_numpy()` (not `.values`) is the recommended API."),

    ex(3, "Copy-on-Write (pandas 3): chained assignment",
       r"""In pandas 3, **Copy-on-Write** is always on: a sub-selection is a *logical copy*.
Test:

```python
df = pd.DataFrame({"x": [1, 2, 3], "y": [10, 20, 30]})
sub = df[df["x"] > 1]
sub["y"] = 0            # does df change?
df["y"][0] = 999        # and this?
```
(a) Check that `df` did not change. (b) Write the right way to set `y = 999` for the row where `x == 1`.""",
       r"""df = pd.DataFrame({"x": [1, 2, 3], "y": [10, 20, 30]})
sub = df[df["x"] > 1]
sub["y"] = 0            # only modifies sub
df["y"][0] = 999        # has NO effect on df in pandas 3 (CoW)
print(df)               # unchanged

df.loc[df["x"] == 1, "y"] = 999   # the right way: a single .loc
df""",
       "Golden rule: **a single `.loc[mask, column] = value`** to modify. No more `SettingWithCopyWarning` in pandas 3, but chains like `df[a][b] = v` fail silently."),

    ex(3, "Advanced index and alignment: reindex",
       r"""```python
s = pd.Series([1.0, 2.0, 3.0], index=pd.to_datetime(["2024-01-01", "2024-01-03", "2024-01-05"]))
```
Reindex `s` onto every calendar day from 1 to 6 January 2024:
(a) without filling, (b) with forward-fill, (c) with 0 for the gaps.""",
       r"""s = pd.Series([1.0, 2.0, 3.0], index=pd.to_datetime(["2024-01-01", "2024-01-03", "2024-01-05"]))
full = pd.date_range("2024-01-01", "2024-01-06")
print(s.reindex(full))
print(s.reindex(full, method="ffill"))
s.reindex(full, fill_value=0)""",
       "`reindex` = \"give me exactly this index\": the basic building block for aligning market calendars."),

    ex(3, "Build a DataFrame from several Series",
       r"""```python
price = pd.Series({"AAPL": 190.0, "MSFT": 410.0, "JPM": 195.0})
qty   = pd.Series({"AAPL": 10, "JPM": 8, "GS": 3})
```
Build `pos` with columns `price` and `qty` (aligned on the index, union of the tickers),
then add `notional = price * qty`. Which tickers have `NaN`?""",
       r"""price = pd.Series({"AAPL": 190.0, "MSFT": 410.0, "JPM": 195.0})
qty = pd.Series({"AAPL": 10, "JPM": 8, "GS": 3})
pos = pd.concat({"price": price, "qty": qty}, axis=1)
pos["notional"] = pos["price"] * pos["qty"]
print(pos[pos.isna().any(axis=1)].index.tolist())
pos""",
       "`pd.concat(dict_of_series, axis=1)` ≈ `pd.DataFrame(dict)` but explicit about the union alignment."),
]
