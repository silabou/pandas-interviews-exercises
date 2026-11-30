from build import ex
from themes.common import BASE

FILE = "12_interview_simulations"
TITLE = "12 · Interview simulations (full cases)"
INTRO = r"""
**Full cases** like those of a "dataframe handling" interview: one dataset, 4-6 chained questions, ~15 minutes each.
Practice in real conditions: timer, no documentation, **think out loud** while coding (explain what you do and why),
always check your results (shapes, NaN, duplicates) before moving on.

Method tips for an interview:
1. `shape`, `dtypes`, `head`, `isna().sum()`, `duplicated().sum()` — always first;
2. rephrase the question and announce your plan ("I group by X, aggregate Y, then sort");
3. code **in small verifiable steps**; 4. sanity checks (sum of shares = 1, no extra rows after a merge...);
5. offer a faster / cleaner version if time allows.
"""
SETUP = BASE + r"""

rng = np.random.default_rng(10)

# --- Case 1: trade blotter
n = 300
day = rng.integers(0, 5, n)
sec = rng.integers(0, 23_400, n)
ts = pd.Timestamp("2024-05-06 09:30") + pd.to_timedelta(day, unit="D") + pd.to_timedelta(sec, unit="s")
base = {"AAPL": 190, "MSFT": 410, "JPM": 195, "XOM": 115}
tick = rng.choice(list(base), n)
blotter = pd.DataFrame({
    "ts": ts, "trader": rng.choice(["T1", "T2", "T3"], n), "ticker": tick,
    "side": rng.choice(["B", "S"], n), "qty": rng.integers(1, 11, n) * 100,
}).assign(price=lambda d: (d["ticker"].map(base) * (1 + rng.normal(0, 0.01, n))).round(2)).sort_values("ts").reset_index(drop=True)

# --- Cases 2/3: allocations, orders
alloc = ds.allocations()
orders, customers, products = ds.orders(), ds.customers(), ds.products()
emp = ds.employees()

# --- Case 4: prices with quality defects
dirty = ds.prices_wide(60)[["AAPL", "MSFT"]].stack().rename("px").reset_index()
dirty.columns = ["date", "ticker", "px"]
dirty = pd.concat([dirty, dirty.sample(3, random_state=1)])                      # 3 exact duplicates
dirty = dirty[~((dirty["ticker"] == "AAPL") & dirty["date"].isin(dirty["date"].unique()[[10, 11, 30]]))]   # 3 missing days (AAPL)
dirty = dirty.sort_values(["ticker", "date"]).reset_index(drop=True)
i_spike = dirty.index[(dirty["ticker"] == "MSFT")][20]
dirty.loc[i_spike, "px"] *= 1.6                                                  # an isolated spike (typo)
print(blotter.shape, dirty.shape)
blotter.head(3)"""

EX = [
    ex(3, "Case 1 — Blotter: positions, VWAP, simplified realized PnL",
       r"""`blotter`: trades (`ts, trader, ticker, side B/S, qty, price`). Answer in order:
1. Signed quantity (`B` = +qty, `S` = −qty) then **final net position** per (trader, ticker).
2. **Buy VWAP** and **sell VWAP** per ticker, and their difference.
3. Total **notional** (qty × price) per trader and share of the total.
4. For `T1` and `AAPL`, the **running position** (cumulative) at each trade and the **cumulative cash flow** (−signed_qty × price).
5. The largest **absolute intraday position** reached (ticker, trader) over the whole period.""",
       r"""b = blotter.assign(sq=np.where(blotter["side"] == "B", blotter["qty"], -blotter["qty"]),
                   notional=lambda d: d["qty"] * d["price"])
# 1
pos = b.groupby(["trader", "ticker"])["sq"].sum().unstack()
# 2
vw = (b.assign(pq=b["price"] * b["qty"]).groupby(["ticker", "side"])[["pq", "qty"]].sum()
      .eval("pq / qty").unstack("side"))
vw["spread"] = vw["S"] - vw["B"]
# 3
notional = b.groupby("trader")["notional"].sum()
share = (notional / notional.sum()).round(3)
# 4
x = b[(b["trader"] == "T1") & (b["ticker"] == "AAPL")].copy()
x["position"] = x["sq"].cumsum()
x["cash"] = (-x["sq"] * x["price"]).cumsum()
# 5
b = b.sort_values("ts")
b["position"] = b.groupby(["trader", "ticker"])["sq"].cumsum()
peak = b.loc[b["position"].abs().idxmax(), ["trader", "ticker", "position"]]
print(share.to_dict(), peak.to_dict())
print(pos)
vw.round(2)"""),

    ex(3, "Case 2 — Customer cohorts: retention",
       r"""From `orders`:
1. Month of the **first order** of each customer (`cohort`).
2. For each order, the number of **months elapsed** since the cohort (`age`).
3. Table cohorts (rows) × age (columns) of the **number of active customers**.
4. Retention rate = active / cohort size (age 0).
5. Cohort with the best mean retention at ages 1 to 3.""",
       r"""o = orders.assign(month=orders["order_date"].dt.to_period("M"))
o["cohort"] = o.groupby("customer_id")["month"].transform("min")
o["age"] = (o["month"] - o["cohort"]).apply(lambda x: x.n)           # Period difference = offset -> integer
cohort_tab = (o.groupby(["cohort", "age"])["customer_id"].nunique().unstack("age").fillna(0).astype(int))
retention = cohort_tab.div(cohort_tab[0], axis=0).round(2)
best = retention.loc[:, 1:3].mean(axis=1).idxmax()
print("best cohort at ages 1-3:", best)
retention.iloc[:6, :6]"""),

    ex(3, "Case 3 — HR hierarchy",
       r"""`emp`: `manager_id` points to `emp_id`. Answer:
1. Number of **direct reports** of each manager (sorted) and their name.
2. The **salary gap** of each employee with their manager (`salary - manager_salary`); how many people earn **more** than their manager?
3. Per department, the **median salary** and the gap between the highest and the lowest.
4. The **top 3 departments** by payroll, with the share of the total.
5. Hires per year and department (cross-table); the year with the most hires in `Quant`.""",
       r"""# 1
reports = emp.groupby("manager_id").size().rename("n_reports")
mgr_names = emp.set_index("emp_id")["name"]
t1 = reports.to_frame().assign(name=lambda d: d.index.map(mgr_names)).sort_values("n_reports", ascending=False)
# 2
msal = emp.set_index("emp_id")["salary"].rename("manager_salary")
e = emp.merge(msal, left_on="manager_id", right_index=True, how="left").assign(gap=lambda d: d["salary"] - d["manager_salary"])
n_more = (e["gap"] > 0).sum()
# 3
dept_stats = emp.groupby("dept")["salary"].agg(median="median", spread=lambda s: s.max() - s.min())
# 4
payroll = emp.groupby("dept")["salary"].sum().nlargest(3)
top3 = (payroll / emp["salary"].sum()).round(3)
# 5
ct = pd.crosstab(emp["hire_date"].dt.year, emp["dept"])
best_year = ct["Quant"].idxmax()
print(n_more, best_year)
t1.head(5)"""),

    ex(4, "Case 4 — Price cleaning: duplicates, missing days, spikes",
       r"""`dirty` (columns `date, ticker, px`, long format) contains 3 problems: exact duplicates, missing business days (AAPL) and an **isolated spike** (typo) on MSFT.
1. Detect and remove the duplicates; count how many.
2. Rebuild a **complete** panel (all business days × 2 tickers) and identify the gaps.
3. Detect the spike: a day where the absolute return exceeds **20%** *and* is followed by a return of opposite sign and comparable size. Fix it (replace with the previous price).
4. Fill the gaps with ffill, then compute the clean daily returns (wide).
5. Check that no NaN remains (apart from the 1st day), nor any absolute return > 10%.""",
       r"""# 1
n_dup = dirty.duplicated().sum()
d = dirty.drop_duplicates().copy()
# 2
bdays = pd.bdate_range(d["date"].min(), d["date"].max())
full = (d.set_index(["date", "ticker"]).reindex(pd.MultiIndex.from_product([bdays, d["ticker"].unique()], names=["date", "ticker"])))
missing = full[full["px"].isna()]
wide = full["px"].unstack("ticker")
# 3: spike = jump > 20% followed by a reversal > 20% of opposite sign
r = wide.pct_change(fill_method=None)
spike = (r.abs() > 0.20) & (r.shift(-1).abs() > 0.20) & (np.sign(r) != np.sign(r.shift(-1)))
wide = wide.mask(spike)                  # the faulty price becomes NaN, it will be filled by ffill
# 4
clean = wide.ffill()
rets = clean.pct_change()
# 5
print(n_dup, len(missing), spike.sum().to_dict(), clean.isna().sum().sum(), rets.abs().max().max().round(3))
rets.dropna().abs().max()""",
       "For spikes: testing the **reversion** (jump then return) avoids deleting real market moves (lasting gaps)."),

    ex(4, "Case 5 — \"Follow or bet against?\" (mini prediction task)",
       r"""On `alloc` (12 allocations × 250 days, daily `ret`):
1. Matrix `R` (dates × allocations).
2. For each (date, allocation): features = **mean and volatility of the 20 past returns** (up to and including the date), target `y` = sign of the **next day's** return (±1).
3. Simple rule: predict `+1` if the 20-day mean > 0, otherwise `-1`. Overall accuracy and **per allocation**.
4. "Contrarian" rule (inverse): accuracy? Which one is better overall? Test on the **2nd half** of the dates only.
5. For each allocation, the cumulative PnL of the "follow the sign of the 20-day mean" strategy (position decided at t, applied to the return of t+1), and rank them.""",
       r"""R = alloc.pivot(index="date", columns="alloc", values="ret")
mean20 = R.rolling(20).mean()
vol20 = R.rolling(20).std()
y = np.sign(R.shift(-1))
pred = np.sign(mean20)
valid = mean20.notna() & y.notna()
acc_all = (pred[valid] == y[valid]).stack().mean()
acc_by_alloc = (pred == y).where(valid).mean()
acc_contra = (-pred == y).where(valid).mean().mean()
half = R.index[len(R) // 2]
second = valid & (R.index >= half)[:, None]
acc_follow_h2 = (pred == y).where(second).stack().mean()
acc_contra_h2 = (-pred == y).where(second).stack().mean()
pnl = (pred * R.shift(-1)).where(valid)              # position decided at t, return of t+1
cum = (1 + pnl.fillna(0)).cumprod().iloc[-1] - 1
print(f"follow {acc_all:.3f} | contrarian {acc_contra:.3f} | 2nd half: follow {acc_follow_h2:.3f} vs contrarian {acc_contra_h2:.3f}")
cum.sort_values(ascending=False).round(3)""",
       "On (nearly) random data, accuracies hover around 50%: that is the right **sanity check** — a 70% model should make you suspect an information leak."),

    ex(4, "Case 6 — Intraday bars: OHLC, VWAP and join with the daily",
       r"""You are given intraday trades on 2 tickers (generate them like this):

```python
rng = np.random.default_rng(7)
m = 4000
tk = rng.choice(["AAA", "BBB"], m)
t = pd.Timestamp("2024-03-04 09:30") + pd.to_timedelta(np.sort(rng.integers(0, 2 * 86_400, m)), unit="s")
px = np.where(tk == "AAA", 100, 50) * np.exp(np.cumsum(rng.normal(0, 0.0005, m)))
ticks = pd.DataFrame({"ts": t, "ticker": tk, "price": px.round(3), "size": rng.integers(1, 20, m) * 10})
```
1. Keep only the ticks between 09:30 and 16:00 (`between_time`).
2. **30-minute** bars per ticker: open, high, low, close, volume, **VWAP**.
3. Return of each bar (close / previous close of the same ticker − 1).
4. **Highest-volume** bar per ticker and per day.
5. Join each bar with the **previous day's close** (daily) via `merge_asof` to compute the return since the previous close.""",
       r"""rng = np.random.default_rng(7)
m = 4000
tk = rng.choice(["AAA", "BBB"], m)
t = pd.Timestamp("2024-03-04 09:30") + pd.to_timedelta(np.sort(rng.integers(0, 2 * 86_400, m)), unit="s")
px_ = np.where(tk == "AAA", 100, 50) * np.exp(np.cumsum(rng.normal(0, 0.0005, m)))
ticks = pd.DataFrame({"ts": t, "ticker": tk, "price": px_.round(3), "size": rng.integers(1, 20, m) * 10})

# 1
tk_ = ticks.set_index("ts").between_time("09:30", "16:00").reset_index()
# 2
tk_["pq"] = tk_["price"] * tk_["size"]
g = tk_.groupby(["ticker", pd.Grouper(key="ts", freq="30min")])
bars = g["price"].agg(open="first", high="max", low="min", close="last")
bars["volume"] = g["size"].sum()
bars["vwap"] = g["pq"].sum() / bars["volume"]
bars = bars[bars["volume"] > 0]
# 3
bars["ret"] = bars.groupby("ticker")["close"].pct_change()
# 4
bars_r = bars.reset_index()
bars_r["day"] = bars_r["ts"].dt.date
biggest = bars_r.loc[bars_r.groupby(["ticker", "day"])["volume"].idxmax(), ["ticker", "ts", "volume"]]
# 5: previous day's close (daily) then merge_asof on 'previous day'
daily = (bars_r.groupby(["ticker", pd.Grouper(key="ts", freq="D")])["close"].last().rename("prev_close").reset_index()
         .assign(date=lambda d: d["ts"] + pd.Timedelta(days=1)).drop(columns="ts"))
bars_r["date"] = bars_r["ts"].dt.normalize()
out = (pd.merge_asof(bars_r.sort_values("ts"), daily.sort_values("date"), left_on="date", right_on="date", by="ticker", allow_exact_matches=True)
       .assign(ret_vs_prev_close=lambda d: d["close"] / d["prev_close"] - 1))
print(len(bars_r), out["prev_close"].notna().sum())
out[["ticker", "ts", "close", "vwap", "prev_close", "ret_vs_prev_close"]].head(6)""",
       "Empty bars (`volume = 0`) are produced by `Grouper` for periods without a trade: filter or fill them as needed."),
]
