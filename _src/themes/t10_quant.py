from build import ex
from themes.common import BASE

FILE = "10_finance_quant"
TITLE = "10 · Pandas applied to quantitative finance"
INTRO = r"""
The typical manipulations of a quant: returns, volatility, Sharpe, drawdown, correlations, weighted portfolios, cross-sectional signals,
sector neutralization, backtests without look-ahead, turnover, lagged features and a binary target (typical of a supervised-learning setup on financial data).

Variables defined in the first cell (each exercise says which one to use):

| Variable | Content | Shape |
|---|---|---|
| `px` | closing prices | dates × 8 tickers |
| `ret` | daily simple returns (`px.pct_change().dropna()`) | dates × 8 tickers |
| `sect` | sector of each ticker | Series indexed by ticker |
| `alloc` | allocations in long format: `date, alloc, ret, turnover, volume_w` | one row per (date, allocation) |
| `R` | allocation returns (`alloc` pivoted) | dates × 12 allocations |
| `ANN` | 252 (trading days per year) | scalar |
"""
SETUP = BASE + r"""

px = ds.prices_wide()
ret = px.pct_change().dropna()
sect = pd.Series(ds.SECTORS, name="sector")
alloc = ds.allocations()
R = alloc.pivot(index="date", columns="alloc", values="ret")
ANN = 252
ret.head(3)"""

EX = [
    ex(1, "Simple, log and cumulative returns",
       r"""**Data: `px`** (closing prices, dates × tickers). Compute: (a) the simple returns, (b) the log returns, (c) the **cumulative return curve** `(1+r).cumprod() - 1`, (d) check that
`exp(sum of log returns) - 1` gives the same total return as (c).""",
       r"""r = px.pct_change()
lr = np.log(px).diff()
cum = (1 + r).cumprod() - 1
tot_from_log = np.exp(lr.sum()) - 1
print(np.allclose(cum.iloc[-1], tot_from_log))
cum.tail(2).round(3)""",
       "Simple returns: additive **across assets**, compounded **over time**. Log returns: additive over time."),

    ex(1, "Annualized statistics",
       r"""**Data: `ret`** (daily simple returns, dates × tickers) and `ANN = 252`.
For each ticker: annualized return (`mean × 252`), annualized volatility (`std × √252`), Sharpe ratio (rf = 0), best and worst day.
Result: a DataFrame with **one ticker per row**, sorted by descending Sharpe.""",
       r"""stats = pd.DataFrame({
    "ann_ret": ret.mean() * ANN,
    "ann_vol": ret.std() * np.sqrt(ANN),
    "best": ret.max(), "worst": ret.min(),
})
stats["sharpe"] = stats["ann_ret"] / stats["ann_vol"]
stats.sort_values("sharpe", ascending=False).round(3)"""),

    ex(1, "Equal-weight portfolio",
       r"""**Data: `ret`** (dates × tickers). (a) Daily return of an equal-weight portfolio (`mean(axis=1)`). (b) Its value curve (base 100).
(c) Its annualized volatility vs the mean of the individual tickers' vols: what do you notice (diversification)?""",
       r"""port = ret.mean(axis=1)
nav = 100 * (1 + port).cumprod()
vol_p = port.std() * np.sqrt(ANN)
vol_avg = (ret.std() * np.sqrt(ANN)).mean()
print(f"portfolio vol {vol_p:.3f} < mean vol of the stocks {vol_avg:.3f}")
nav.tail(2).round(2)"""),

    ex(1, "Correlation matrix",
       r"""**Data: `ret`** (dates × tickers). (a) Correlation matrix of the returns. (b) Mean off-diagonal correlation. (c) The ticker most correlated with `AAPL`.""",
       r"""c = ret.corr()
mean_off = (c.values.sum() - len(c)) / (len(c) ** 2 - len(c))
best = c["AAPL"].drop("AAPL").idxmax()
print(round(mean_off, 3), best)
c.round(2)"""),

    ex(2, "Weighted portfolio: aligning the weights",
       r"""**Data: `ret`** and the weight vector below.

```python
w = pd.Series({"AAPL": 0.3, "MSFT": 0.3, "JPM": 0.2, "XOM": 0.2})
```
Daily portfolio return with **constant** weights `w` (other tickers = 0). Do it (a) with `(ret * w).sum(axis=1)`, (b) with `ret[w.index] @ w`, (c) via `reindex` to get a vector over all tickers.""",
       r"""w = pd.Series({"AAPL": 0.3, "MSFT": 0.3, "JPM": 0.2, "XOM": 0.2})
a = (ret * w).sum(axis=1)                 # alignment on the columns; columns without weight -> NaN ignored by sum
b = ret[w.index] @ w
c = ret @ w.reindex(ret.columns, fill_value=0)
print(np.allclose(a, b), np.allclose(b, c))
a.head(3)""",
       "`ret @ w` (matrix product) is the fastest and cleanest form. Always check that `w.index` ⊂ `ret.columns`."),

    ex(2, "Rolling statistics",
       r"""**Data: `ret`** (dates × tickers). First build the equal-weight portfolio return (`port = ret.mean(axis=1)`), then compute on `port`:
(a) the 60-day rolling Sharpe (annualized), (b) the 20-day rolling volatility (annualized), (c) the 60-day rolling **hit ratio** (share of positive days).""",
       r"""port = ret.mean(axis=1)
roll_sharpe = port.rolling(60).mean() / port.rolling(60).std() * np.sqrt(ANN)
roll_vol = port.rolling(20).std() * np.sqrt(ANN)
roll_hit = (port > 0).rolling(60).mean()
pd.DataFrame({"sharpe": roll_sharpe, "vol": roll_vol, "hit": roll_hit}).dropna().tail(3).round(3)"""),

    ex(2, "Cross-section: rank and z-score per date",
       r"""**Data: `ret`** (dates × tickers): (a) cross-sectional rank of the returns per date (`axis=1`), (b) cross-sectional z-score per date ((x − row mean) / row standard deviation),
(c) check that the mean of each row is ≈ 0 and the standard deviation ≈ 1.""",
       r"""rk = ret.rank(axis=1)
z = ret.sub(ret.mean(axis=1), axis=0).div(ret.std(axis=1), axis=0)
print(z.mean(axis=1).abs().max().round(10), z.std(axis=1).round(6).unique())
rk.head(3)""",
       "Trap: `ret - ret.mean(axis=1)` is **wrong** (alignment on the columns). You need `sub(..., axis=0)`."),

    ex(2, "Beta to the market",
       r"""**Data: `ret`** (dates × tickers). Market = equal-weight return (`mkt = ret.mean(axis=1)`). For each ticker: `beta = cov(r_i, r_m) / var(r_m)`.
Compare with the slope of an `np.polyfit` regression. Then compute the **60-day rolling beta** of `AAPL` (column `ret["AAPL"]`).""",
       r"""mkt = ret.mean(axis=1)
beta = ret.apply(lambda s: s.cov(mkt)) / mkt.var()
chk = np.polyfit(mkt, ret["AAPL"], 1)[0]
roll_beta = ret["AAPL"].rolling(60).cov(mkt) / mkt.rolling(60).var()
print(round(beta["AAPL"], 4), round(chk, 4))
roll_beta.dropna().tail(3).round(3)"""),

    ex(2, "Turnover from weights",
       r"""**Data: the weights DataFrame `w` below** (rows = dates, columns = assets, each row sums to 1).

```python
w = pd.DataFrame({"A": [0.5, 0.4, 0.4, 0.0], "B": [0.5, 0.6, 0.3, 1.0]}, index=pd.date_range("2024-01-01", periods=4))
```
Daily turnover = `sum(|w_t - w_{t-1}|) / 2`. Compute it and give the mean turnover. What is the value on the first day?""",
       r"""w = pd.DataFrame({"A": [0.5, 0.4, 0.4, 0.0], "B": [0.5, 0.6, 0.3, 1.0]}, index=pd.date_range("2024-01-01", periods=4))
to = w.diff().abs().sum(axis=1) / 2        # 1st day: NaN diff -> sum = 0 (skipna)
to.iloc[0] = np.nan                         # we explicitly set it to NaN
print(to.mean())
to"""),

    ex(3, "Momentum signal, backtest and look-ahead",
       r"""**Data: `px`** (prices, dates × tickers) and `ANN = 252`.

**(a)** Momentum signal: return over the last 60 days **skipping the last 5** (`px.shift(5) / px.shift(60) - 1`). At each date:
long the 3 best, short the 3 worst (weights ±1/3), **held for the next day**. Compute the daily long-short PnL and its annualized Sharpe.

**(b)** Look-ahead demonstration: take the "signal" `s = the day's return` (returns `px.pct_change()`, demeaned per date, normalized by the sum of |s|) as weights.
Compute the PnL by applying these weights **the same day** (`w * r`) and then **the next day** (`w.shift(1) * r`). Compare the Sharpes: what do you conclude?""",
       r"""sig = px.shift(5) / px.shift(60) - 1
rk = sig.rank(axis=1, ascending=False)          # 1 = best
n = sig.notna().sum(axis=1)
w = (pd.DataFrame(0.0, index=sig.index, columns=sig.columns)
     .mask(rk <= 3, 1 / 3)                     # 3 best: long
     .mask(rk.gt(n - 3, axis=0), -1 / 3))      # 3 worst: short
r = px.pct_change()
pnl = (w.shift(1) * r).sum(axis=1)                 # weights known at t-1 applied to the return of t
sharpe = lambda s: s.mean() / s.std() * np.sqrt(ANN)
valid = sig.dropna(how="all").index[1:]
print(f"(a) momentum: Sharpe {sharpe(pnl.loc[valid]):.2f}")

# (b) blatant look-ahead: we use the day's return to build the day's weights
s_ = r.sub(r.mean(axis=1), axis=0)
w2 = s_.div(s_.abs().sum(axis=1), axis=0)
leak = (w2 * r).sum(axis=1).dropna()                  # same day: cheating
honest = (w2.shift(1) * r).sum(axis=1).dropna()       # next day: honest
print(f"(b) Sharpe with look-ahead {sharpe(leak):.1f} vs honest {sharpe(honest):.2f}")
w.loc[valid].tail(2)""",
       "Rule: `weight(t) × return(t+1)` ⇔ `w.shift(1) × r(t)`. A Sharpe of 20+ on market data is **always** a look-ahead: it's the first verification reflex in an interview."),

    ex(3, "Sector neutralization",
       r"""**Data: `ret`** (dates × tickers) and `sect` (Series: ticker → sector).
From the cross-sectional signal `sig = ret.rolling(10).mean()`: (a) subtract from each value the **mean of its sector on the same date** (neutralization),
(b) check that the mean per (date, sector) is ≈ 0. Hint: long format with `stack`, then `groupby([date, sector]).transform("mean")`.""",
       r"""sig = ret.rolling(10).mean().dropna()
s = sig.stack().rename("sig").reset_index()
s.columns = ["date", "ticker", "sig"]
s["sector"] = s["ticker"].map(sect)
s["sig_neu"] = s["sig"] - s.groupby(["date", "sector"])["sig"].transform("mean")
chk = s.groupby(["date", "sector"])["sig_neu"].mean().abs().max()
print(round(chk, 12))
s.head(4)"""),

    ex(3, "Information Coefficient (IC) per date",
       r"""**Data: `ret`** (dates × tickers). Signal: `sig = ret.rolling(10).mean()`; target: next day's return `fwd = ret.shift(-1)`.
(a) **Rank IC** per date (Spearman correlation between the two rows), (b) mean IC,
(c) ICIR = mean IC / standard deviation of the IC. No `for` loop (idea: Spearman = Pearson on the ranks).""",
       r"""sig = ret.rolling(10).mean()
fwd = ret.shift(-1)
a = sig.rank(axis=1)
b = fwd.rank(axis=1)
ic = a.corrwith(b, axis=1)           # row-by-row correlation (Pearson on ranks = Spearman)
ic = ic.dropna()
print(f"mean IC {ic.mean():.4f} | ICIR {ic.mean() / ic.std():.3f} | n={len(ic)}")
ic.head(3)""",
       "`DataFrame.corrwith(other, axis=1)`: **per-row** correlation, the trick for a vectorized cross-sectional IC."),

    ex(3, "Performance per allocation (per-strategy report)",
       r"""**Data: `alloc`** (long format: one row per (date, allocation), columns `date, alloc, ret, turnover, volume_w`).
Build a table with **one allocation per row**: annualized return, annualized vol, Sharpe, max drawdown, hit ratio, mean turnover,
and rank the allocations by Sharpe. The max drawdown is computed on the compounded cumulative curve.""",
       r"""def max_dd(r):
    nav = (1 + r).cumprod()
    return (nav / nav.cummax() - 1).min()

g = alloc.sort_values(["alloc", "date"]).groupby("alloc")
tab = pd.DataFrame({
    "ann_ret": g["ret"].mean() * ANN,
    "ann_vol": g["ret"].std() * np.sqrt(ANN),
    "max_dd": g["ret"].apply(max_dd),
    "hit": g["ret"].apply(lambda s: (s > 0).mean()),
    "turnover": g["turnover"].mean(),
})
tab["sharpe"] = tab["ann_ret"] / tab["ann_vol"]
tab.sort_values("sharpe", ascending=False).round(3)"""),

    ex(3, "Features / target construction: 20 past days → next day's sign",
       r"""**Data: `R`** (allocation returns, dates × allocations).
For each (date, allocation), build the 20 past returns `ret_0 ... ret_19` (`ret_0` = the day's return, `ret_19` = 19 days ago)
and the target `y = (next day's return > 0)`. Long format, one row = (date, alloc), no NaN. Give the shape of the table and the proportion of `y = 1`.
**Keep the result in a variable `data`**: the next exercise uses it.""",
       r"""feats = {f"ret_{k}": R.shift(k) for k in range(20)}
X = pd.concat(feats, axis=1)                               # MultiIndex columns (ret_k, alloc)
X = X.stack()                                              # long: index (date, alloc)
y = (R.shift(-1) > 0).where(R.shift(-1).notna()).stack().rename("y")
data = X.join(y, how="inner").dropna().reset_index()
print(data.shape, round(data["y"].mean(), 3))
data.iloc[:3, :6]""",
       "Check there is no leak: `ret_0` = return of `t` (known), `y` = return of `t+1`. In a train/test split, cut **by date**, never at random."),

    ex(3, "Temporal train / test split",
       r"""**Data: the `data` DataFrame built in the previous exercise** (columns `date, alloc, ret_0 ... ret_19, y`).
(a) Split into train (dates < 2023-10-01) and test (dates ≥ 2023-10-01); (b) class balance in each;
(c) baseline "sign of the day's return" (`ret_0 > 0` predicts `y`): accuracy on train and test.""",
       r"""feats = {f"ret_{k}": R.shift(k) for k in range(20)}
X = pd.concat(feats, axis=1).stack()
y = (R.shift(-1) > 0).where(R.shift(-1).notna()).stack().rename("y")
data = X.join(y, how="inner").dropna().reset_index()
train = data[data["date"] < "2023-10-01"]
test = data[data["date"] >= "2023-10-01"]
acc = lambda d: ((d["ret_0"] > 0) == d["y"].astype(bool)).mean()
print(len(train), len(test), train["y"].mean().round(3), test["y"].mean().round(3))
print(f"baseline train {acc(train):.3f} | test {acc(test):.3f}")"""),

    ex(4, "Transaction costs and normalized weights",
       r"""**Data: `ret`** (dates × tickers) and `ANN = 252`. Take a raw signal `raw = -ret.rolling(5).mean()` (reversal). At each date: (a) make it **dollar-neutral** (subtract the row mean), (b) set it to **leverage 1** (divide by the sum of |w|) to get weights `w`,
(c) compute the gross PnL `(w.shift(1) * ret).sum(axis=1)`, (d) the costs = 5 bps × turnover (`sum |Δw|`), (e) the net PnL, then the gross vs net Sharpe.""",
       r"""raw = -ret.rolling(5).mean()
w = raw.sub(raw.mean(axis=1), axis=0)
w = w.div(w.abs().sum(axis=1), axis=0)
gross = (w.shift(1) * ret).sum(axis=1)
turnover = w.diff().abs().sum(axis=1)
cost = 0.0005 * turnover.shift(1)          # cost paid on the day we rebalanced
net = gross - cost
v = w.dropna(how="all").index[2:]
sharpe = lambda s: s.mean() / s.std() * np.sqrt(ANN)
print(f"gross Sharpe {sharpe(gross.loc[v]):.2f} | net {sharpe(net.loc[v]):.2f} | mean turnover {turnover.loc[v].mean():.2f}")
w.abs().sum(axis=1).dropna().round(6).unique()[:1]"""),

    ex(4, "Vectorized cross-sectional regression per date (Fama-MacBeth)",
       r"""**Data: `ret`** (dates × tickers). For each date `t`, regress (cross-section over the tickers) the return `ret_t` on the signal `sig_{t-1} = ret.shift(1).rolling(10).mean()` and get the slope and t-stat.
Vectorized version: slope = cov(x,y)/var(x) per row. Give the mean slope and its t-stat (`mean / (std/√T)`).""",
       r"""x = ret.shift(1).rolling(10).mean()
y = ret
xc = x.sub(x.mean(axis=1), axis=0)
yc = y.sub(y.mean(axis=1), axis=0)
slope = (xc * yc).sum(axis=1) / (xc ** 2).sum(axis=1)       # OLS slope per date
slope = slope.dropna()
t_stat = slope.mean() / (slope.std() / np.sqrt(len(slope)))
print(f"mean slope {slope.mean():.4f} | t-stat {t_stat:.2f} | n={len(slope)}")
slope.head(3)""",
       "When asked \"do a regression per group/date without a loop\", think closed-form formulas (cov/var) with column operations."),
]
