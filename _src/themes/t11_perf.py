from build import ex
from themes.common import BASE

FILE = "11_performance_idioms"
TITLE = "11 · Performance, idioms and pitfalls"
INTRO = r"""
In an interview you are often asked *"can you do it without a loop?"* or *"how would you speed it up?"*. This notebook covers: vectorization vs `apply`/`iterrows`,
`category` types, `query`/`eval`, `merge` vs `map`, pandas 3 pitfalls (Copy-on-Write, `str` dtype), and classic beginner mistakes.
"""
SETUP = BASE + r"""
import time

big = pd.DataFrame({
    "k": np.random.default_rng(0).integers(0, 1000, 200_000),
    "x": np.random.default_rng(1).normal(size=200_000),
    "y": np.random.default_rng(2).normal(size=200_000),
    "s": np.random.default_rng(3).choice(["alpha", "beta", "gamma", "delta"], 200_000),
})

def timeit(f, n=1):
    t = time.perf_counter()
    for _ in range(n):
        out = f()
    return (time.perf_counter() - t) / n, out

big.head(3)"""

EX = [
    ex(1, "Loop vs vectorization",
       r"""Compute `z = x**2 + y**2` for `big` in 3 ways: (a) an `iterrows` loop over **the first 5,000 rows** (already slow), (b) `apply(axis=1)` on the same rows,
(c) vectorized on **all** rows. Compare the timings (with `timeit`).""",
       r"""small = big.head(5_000)
t_iter, _ = timeit(lambda: [r.x ** 2 + r.y ** 2 for _, r in small.iterrows()])
t_apply, _ = timeit(lambda: small.apply(lambda r: r["x"] ** 2 + r["y"] ** 2, axis=1))
t_vec, z = timeit(lambda: big["x"] ** 2 + big["y"] ** 2)
print(f"iterrows {t_iter:.3f}s | apply {t_apply:.3f}s | vectorized (200k rows) {t_vec:.5f}s")
z.head(3)""",
       "iterrows / apply(axis=1): several orders of magnitude slower. As a last resort: `itertuples()` (fast) or `numpy`."),

    ex(1, "category for repetitive strings",
       r"""Convert `big["s"]` to `category`: measure the memory savings and the time gain of a `groupby("s")["x"].mean()`.""",
       r"""m_before = big["s"].memory_usage(deep=True)
b2 = big.assign(s=big["s"].astype("category"))
m_after = b2["s"].memory_usage(deep=True)
t1, r1 = timeit(lambda: big.groupby("s")["x"].mean(), 5)
t2, r2 = timeit(lambda: b2.groupby("s", observed=True)["x"].mean(), 5)
print(f"memory {m_before/1e6:.1f} MB -> {m_after/1e6:.1f} MB | time {t1*1e3:.1f} ms -> {t2*1e3:.1f} ms")
r2""",
       "With pandas 3, strings are already more compact (`str` dtype), but `category` remains unbeatable for few distinct values."),

    ex(2, "Native groupby functions vs lambda",
       r"""Compute the mean of `x` per `k` in two ways: `groupby("k")["x"].mean()` and `groupby("k")["x"].apply(lambda s: s.mean())`. Compare. Then `transform("mean")` vs `transform(lambda s: s.mean())`.""",
       r"""t_nat, a = timeit(lambda: big.groupby("k")["x"].mean(), 3)
t_lam, b = timeit(lambda: big.groupby("k")["x"].apply(lambda s: s.mean()), 1)
t_tn, _ = timeit(lambda: big.groupby("k")["x"].transform("mean"), 3)
t_tl, _ = timeit(lambda: big.groupby("k")["x"].transform(lambda s: s.mean()), 1)
print(np.allclose(a, b))
print(f"native mean {t_nat*1e3:.1f} ms vs lambda {t_lam*1e3:.0f} ms | native transform {t_tn*1e3:.1f} ms vs lambda {t_tl*1e3:.0f} ms")""",
       "Pass the function **name** (`'mean'`, `'sum'`, `'std'`...): pandas uses optimized C code; a lambda forces a Python loop per group."),

    ex(2, "map vs merge to enrich a column",
       r"""`lookup = pd.Series({k: k * 2 for k in range(1000)})`. Add to `big` the value of `lookup` for each `k`: (a) `big["k"].map(lookup)`, (b) `merge`. Compare the timings, check equality.""",
       r"""lookup = pd.Series({k: k * 2 for k in range(1000)}, name="v")
t_map, a = timeit(lambda: big["k"].map(lookup), 3)
t_merge, b = timeit(lambda: big.merge(lookup.rename_axis("k").reset_index(), on="k", how="left")["v"], 3)
print(np.array_equal(a.to_numpy(), b.to_numpy()), f"map {t_map*1e3:.1f} ms | merge {t_merge*1e3:.1f} ms")""",
       "`map` with a Series (or dict) is ideal for a **single-column** lookup. `merge` for several columns / multiple keys."),

    ex(2, "query / eval and masks",
       r"""Filter `big` with `x > 0 and y < 0 and s == "beta"`: (a) classic boolean mask, (b) `query`. Why is `query` only advantageous on **large** DataFrames?""",
       r"""t_mask, a = timeit(lambda: big[(big["x"] > 0) & (big["y"] < 0) & (big["s"] == "beta")], 5)
t_q, b = timeit(lambda: big.query("x > 0 and y < 0 and s == 'beta'"), 5)
print(len(a) == len(b), f"mask {t_mask*1e3:.1f} ms | query {t_q*1e3:.1f} ms")""",
       "`query`/`eval` mostly win on readability (and a bit on memory via numexpr if installed), rarely on raw speed."),

    ex(2, "Avoid concat in a loop",
       r"""Build a 2,000-row DataFrame by appending row by row **(bad way)** `df = pd.concat([df, new_row])` in a loop, then **(good way)** by accumulating in a list and a single `concat`.
Compare the timings.""",
       r"""def bad(n=1000):
    df = pd.DataFrame(columns=["a", "b"])
    for i in range(n):
        df = pd.concat([df, pd.DataFrame({"a": [i], "b": [i * 2]})], ignore_index=True)
    return df

def good(n=1000):
    rows = [{"a": i, "b": i * 2} for i in range(n)]
    return pd.DataFrame(rows)

t_bad, a = timeit(bad)
t_good, b = timeit(good)
print(a.shape == b.shape, f"concat in a loop {t_bad:.2f}s | list then DataFrame {t_good*1e3:.1f} ms")""",
       "A DataFrame is fixed-size: every `concat` copies everything. **Accumulate in a list**, build at the end."),

    ex(3, "Pandas → numpy for heavy computations",
       r"""Compute `np.where(x > 0, x * y, -y)` on `big`: (a) with pandas Series, (b) on the `.to_numpy()` arrays. Then compute the **rolling correlation** over 100 observations of `x` and `y`
with pandas (`rolling(100).corr`): how long does it take?""",
       r"""x, y = big["x"], big["y"]
t_pd, a = timeit(lambda: np.where(x > 0, x * y, -y), 5)
xn, yn = x.to_numpy(), y.to_numpy()
t_np, b = timeit(lambda: np.where(xn > 0, xn * yn, -yn), 5)
t_roll, rc = timeit(lambda: x.rolling(100).corr(y))
print(np.allclose(a, b), f"pandas {t_pd*1e3:.2f} ms | numpy {t_np*1e3:.2f} ms | rolling corr {t_roll*1e3:.0f} ms")
rc.dropna().head(2)"""),

    ex(3, "Trap: copy vs view, SettingWithCopy, pandas 3",
       r"""Say what each snippet gives in **pandas 3** (guess, then run):

```python
a = pd.DataFrame({"v": [1, 2, 3]})
b = a                       # (1) b = a ; b.loc[0, "v"] = 100 ; a ?
c = a.copy()                # (2) c.loc[0, "v"] = -1 ; a ?
s = a["v"]                  # (3) s.iloc[0] = 999 ; a ?
```""",
       r"""a = pd.DataFrame({"v": [1, 2, 3]})
b = a
b.loc[0, "v"] = 100            # (1) b AND a are the SAME object -> a modified
print(a["v"].tolist())

c = a.copy()
c.loc[0, "v"] = -1              # (2) independent copy -> a unchanged
print(a["v"].tolist())

s = a["v"]
s.iloc[0] = 999                 # (3) pandas 3 (CoW): s is a logical copy -> a unchanged
print(a["v"].tolist())""",
       "(1) is classic Python aliasing (same object). (2)(3): in pandas 3 copies never propagate to the parent object. No more defensive `.copy()` everywhere, but `df2 = df` is still the same object."),

    ex(3, "str dtype and NaN in pandas 3",
       r"""Test: `s = pd.Series(["a", None, "c"])`. What is its dtype? What do `s.isna()`, `s.str.upper()`, `s == "a"` give (and what is `(s == "b")` at the missing position)?
Compare with `s.astype(object)`.""",
       r"""s = pd.Series(["a", None, "c"])
print(s.dtype, s.isna().tolist())
print(s.str.upper().tolist())
print((s == "a").tolist(), (s == "b").tolist())     # 'str' dtype: comparison -> False (not NaN)
so = s.astype(object)
print(so.dtype, so.str.upper().tolist())""",
       "pandas 3: `str` dtype (Arrow backend if available, otherwise Python); the missing value is `NaN`. Comparisons return `False` on missing (classic boolean)."),

    ex(3, "Sorting and fast lookup with the index",
       r"""On `big`, do `idx = big.set_index("k").sort_index()` then compare: `big[big["k"] == 500]` vs `idx.loc[500]`, repeated 50 times. What happens if the index is not sorted?""",
       r"""idx_sorted = big.set_index("k").sort_index()
idx_unsorted = big.set_index("k")
t_mask, a = timeit(lambda: big[big["k"] == 500], 50)
t_sorted, b = timeit(lambda: idx_sorted.loc[500], 50)
t_unsorted, c = timeit(lambda: idx_unsorted.loc[500], 50)
print(len(a) == len(b) == len(c), f"mask {t_mask*1e3:.2f} ms | sorted index {t_sorted*1e3:.3f} ms | unsorted index {t_unsorted*1e3:.2f} ms")""",
       "Sorted index → binary search (log n). Useful for thousands of repeated lookups; otherwise `groupby` + `get_group` or a dict."),

    ex(4, "Rewrite without a loop: worst losing streak",
       r"""You are given a DataFrame `d` (dates × 1,000 columns) of returns. For each column, compute the **longest consecutive run of negative returns**, without looping over the columns with a slow `apply`
(2D vectorization). Test on `d = pd.DataFrame(np.random.default_rng(0).normal(size=(500, 1000)))`.""",
       r"""d = pd.DataFrame(np.random.default_rng(0).normal(size=(500, 1000)))
neg = (d < 0).to_numpy()
# vectorized run-length: counter that restarts at 0 on each positive return
run = np.zeros_like(neg, dtype=np.int32)
run[0] = neg[0]
for i in range(1, len(neg)):                 # loop over the ROWS (500) rather than columns (1000) x rows
    run[i] = np.where(neg[i], run[i - 1] + 1, 0)
res_vec = pd.Series(run.max(axis=0), index=d.columns)

# check against a naive per-column version
def longest(s):
    b = (s < 0)
    blk = (b != b.shift()).cumsum()
    return b.groupby(blk).cumsum().max()
chk = d.iloc[:, :5].apply(longest)
print(np.array_equal(res_vec.iloc[:5].to_numpy(), chk.to_numpy()), res_vec.max())""",
       "When an operation is sequential, loop over the **shortest** dimension and vectorize the other."),
]
