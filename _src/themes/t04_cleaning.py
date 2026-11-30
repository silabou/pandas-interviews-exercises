from build import ex
from themes.common import BASE

FILE = "04_missing_values_cleaning"
TITLE = "04 · Missing values and data cleaning"
INTRO = r"""
Real data is dirty: NaN, sentinels (`-999`), mixed types, whitespace, casing, duplicates, ambiguous dates,
outliers. Knowing how to clean **quickly and cleanly** is what separates a comfortable candidate from one who improvises.

Datasets: `messy = ds.messy()`, `emp = ds.employees()`, prices `px = ds.prices_wide()` with holes.
"""
SETUP = BASE + r"""

messy = ds.messy()
emp = ds.employees()
px = ds.prices_wide(n_days=15)[["AAPL", "MSFT", "JPM"]]
rng = np.random.default_rng(0)
px_holes = px.mask(rng.random(px.shape) < 0.25)   # prices with ~25% holes
messy"""

EX = [
    ex(1, "Detect missing values",
       r"""On `emp`: (a) number of NaN per column, (b) percentage of NaN per column (rounded to 1 decimal),
(c) number of rows with **at least one** NaN, (d) number of **complete** rows.""",
       r"""a = emp.isna().sum()
b = (emp.isna().mean() * 100).round(1)
c = emp.isna().any(axis=1).sum()
d = emp.notna().all(axis=1).sum()
print(c, d)
b[b > 0]"""),

    ex(1, "Basic fillna / dropna",
       r"""On `emp`: (a) replace missing `rating`s with the **median**; (b) drop the rows where `rating` OR `manager_id` is missing;
(c) drop the columns that have more than 10% NaN.""",
       r"""a = emp["rating"].fillna(emp["rating"].median())
b = emp.dropna(subset=["rating", "manager_id"])
c = emp.loc[:, emp.isna().mean() <= 0.10]
print(len(b), c.columns.tolist())""",
       "`dropna(thresh=k)`: keeps the rows with at least `k` non-null values."),

    ex(1, "ffill / bfill on prices",
       r"""On `px_holes`: (a) fill the holes with the last known price (`ffill`); (b) then what remains (start of series) with the
next known price (`bfill`); (c) how many NaN remain at the end? (d) linear interpolation instead of ffill.""",
       r"""a = px_holes.ffill()
b = a.bfill()
print(b.isna().sum().sum())
d = px_holes.interpolate(method="linear")
d.round(2).head()""",
       "In finance: `ffill` (the last known price) is the norm; `interpolate` creates information \"from the future\" (look-ahead)!"),

    ex(1, "Replace sentinel values",
       r"""In `messy`, the `salary` column contains text (`"52,000"`, `"n/a"`, `"-999"`, `"47 500"`).
Convert it to a clean float: remove commas and spaces, treat `n/a` and `-999` as missing.""",
       r"""s = (messy["salary"].str.replace(r"[,\s]", "", regex=True)
     .replace({"n/a": np.nan, "-999": np.nan}))
sal = pd.to_numeric(s)          # errors='coerce' if you want to be tolerant
sal""",
       "`pd.to_numeric(..., errors='coerce')` turns anything non-numeric into NaN — handy but it **hides errors**: count them."),

    ex(2, "Clean strings",
       r"""In `messy`: normalize `name` (strip leading/trailing whitespace **and** collapse repeated spaces, Title Case),
lowercase `email`. NaN must stay NaN.""",
       r"""res = messy.assign(
    name=messy["name"].str.strip().str.replace(r"\s+", " ", regex=True).str.title(),
    email=messy["email"].str.lower(),
)
res[["name", "email"]]"""),

    ex(2, "Mixed dates",
       r"""`messy["joined"]` mixes `YYYY-MM-DD`, `DD/MM/YYYY` and an invalid value. Parse both formats correctly
(invalid → `NaT`). How many `NaT`?""",
       r"""j = messy["joined"]
d1 = pd.to_datetime(j, format="%Y-%m-%d", errors="coerce")
d2 = pd.to_datetime(j, format="%d/%m/%Y", errors="coerce")
parsed = d1.fillna(d2)              # try format 1, then format 2 for the holes
print(parsed.isna().sum())
parsed""",
       "Never let pandas guess an ambiguous format (day/month): specify `format=`."),

    ex(2, "Business duplicates",
       r"""In `messy`, which rows are duplicates on (`name` cleaned to lowercase without extra spaces, lowercase `email`)?
Drop them keeping the first occurrence, then reset the index.""",
       r"""n = messy["name"].str.strip().str.lower().str.replace(r"\s+", " ", regex=True)
e = messy["email"].str.lower()
dup = pd.DataFrame({"n": n, "e": e}).duplicated(keep="first")
print(dup.tolist())
messy.loc[~dup].reset_index(drop=True)"""),

    ex(2, "Fill with the group median",
       r"""In `emp`, replace missing `rating`s with the **median rating of their department** (not the global median).""",
       r"""filled = emp["rating"].fillna(emp.groupby("dept")["rating"].transform("median"))
print(emp["rating"].isna().sum(), "->", filled.isna().sum())""",
       "`fillna(Series)` aligns on the index: perfect with `transform`."),

    ex(2, "NaN behavior in aggregations",
       r"""```python
s = pd.Series([1.0, np.nan, 3.0])
t = pd.Series([np.nan, np.nan])
```
Give: `s.sum()`, `s.mean()`, `s.sum(skipna=False)`, `t.sum()`, `t.sum(min_count=1)`, `(s + 1).count()`, `s.size`.
Explain the difference between `count` and `size`. What does `np.nan == np.nan` give?""",
       r"""s = pd.Series([1.0, np.nan, 3.0])
t = pd.Series([np.nan, np.nan])
print(s.sum(), s.mean(), s.sum(skipna=False), t.sum(), t.sum(min_count=1), (s + 1).count(), s.size)
print(np.nan == np.nan, np.isnan(np.nan), pd.isna(None))""",
       "`count` = non-NaN, `size` = everything. Sum of an empty/NaN series = 0 unless `min_count=1`. `NaN != NaN`: always use `isna()`."),

    ex(3, "Outliers: IQR, winsorization, z-score",
       r"""On `emp["salary"]`: (a) IQR bounds (Q1 - 1.5 IQR, Q3 + 1.5 IQR) and number of outliers; (b) a series **winsorized** at the
1% and 99% quantiles; (c) rows whose |z-score| > 2.""",
       r"""s = emp["salary"]
q1, q3 = s.quantile([.25, .75])
iqr = q3 - q1
lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
print("IQR outliers:", ((s < lo) | (s > hi)).sum())
wins = s.clip(*s.quantile([.01, .99]))
z = (s - s.mean()) / s.std()
emp[z.abs() > 2][["name", "salary"]]""",
       "Winsorizing = `clip` at quantiles: the standard tool for cleaning signals in finance."),

    ex(3, "Full cleaning pipeline",
       r"""Clean `messy` in **a single chain**: proper names, numeric `salary` (sentinels → NaN), datetime `joined` (2 formats), lowercase email,
removal of exact duplicates after cleaning, missing `score` replaced by the mean score. Return the clean DataFrame and its `dtypes`.""",
       r"""def to_date(s):
    return pd.to_datetime(s, format="%Y-%m-%d", errors="coerce").fillna(pd.to_datetime(s, format="%d/%m/%Y", errors="coerce"))

clean = (messy
         .assign(
             name=lambda d: d["name"].str.strip().str.replace(r"\s+", " ", regex=True).str.title(),
             salary=lambda d: pd.to_numeric(d["salary"].str.replace(r"[,\s]", "", regex=True)
                                            .replace({"n/a": np.nan, "-999": np.nan})),
             joined=lambda d: to_date(d["joined"]),
             email=lambda d: d["email"].str.lower(),
         )
         .drop_duplicates()
         .assign(score=lambda d: d["score"].fillna(d["score"].mean()))
         .reset_index(drop=True))
print(clean.dtypes)
clean""",
       "Writing small functions (`to_date`) and plugging them into `assign` makes the cleaning testable."),

    ex(3, "Completing a calendar: ffill with a limit",
       r"""`px_holes` has NaNs. (a) Fill the holes with `ffill(limit=2)` (no more than 2 days in a row). (b) Find, for each column, the
**longest consecutive run of NaN** in the original series.""",
       r"""a = px_holes.ffill(limit=2)

def longest_nan_run(s):
    isna = s.isna()
    block = (isna != isna.shift()).cumsum()
    return isna.groupby(block).sum().max()

b = px_holes.apply(longest_nan_run)
print(b.to_dict())
a.isna().sum().to_dict()""",
       "Same trick as for sign streaks: `(x != x.shift()).cumsum()` to number the blocks."),

    ex(4, "Fill only the \"interior\" NaNs",
       r"""We want to `ffill` the holes **in the middle** of each series, but **leave as NaN** the holes at the start **and** at the end
(a stock not yet listed or already delisted). Implement it on `px_holes` with `first_valid_index` / `last_valid_index`
or `interpolate(limit_area="inside")`.""",
       r"""# ffill everything, then mask what is before the 1st valid price / after the last one
filled = px_holes.ffill()
first = px_holes.apply(lambda s: s.first_valid_index())
last = px_holes.apply(lambda s: s.last_valid_index())
idx = px_holes.index.to_series()
inside = pd.DataFrame({c: (idx >= first[c]) & (idx <= last[c]) for c in px_holes.columns})
res = filled.where(inside)
# check: remaining NaN = only before first_valid or after last_valid
print(res.isna().sum().to_dict(), px_holes.isna().sum().to_dict())
res.round(2)""",
       "For a **linear** interpolation that only touches the interior: `px_holes.interpolate(limit_area='inside')`."),
]
