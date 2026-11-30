from build import ex
from themes.common import BASE

FILE = "08_time_series"
TITLE = "08 · Time series"
INTRO = r"""
`DatetimeIndex`, slicing by dates, `resample`, `rolling`, `expanding`, `ewm`, `shift`, `asfreq`, business days, time zones.
Beware of the modern frequency aliases: `"ME"` (month end), `"h"`, `"min"`, `"B"` (business day), `"W"`.

Datasets: `px = ds.prices_wide()` (8 stocks, 300 business days), `alloc`.
"""
SETUP = BASE + r"""

px = ds.prices_wide()
alloc = ds.allocations()
ret = px.pct_change().dropna()
px.head(3)"""

EX = [
    ex(1, "Dates: creation and accessors",
       r"""(a) Create a `DatetimeIndex` of all business days of January 2024 (`bdate_range`). (b) Convert `["2024-03-05", "2024-03-06"]` to datetimes.
(c) For `px.index`, give the weekday name of the first date, and the number of dates per month (`value_counts` on `index.month`).""",
       r"""a = pd.bdate_range("2024-01-01", "2024-01-31")
b = pd.to_datetime(["2024-03-05", "2024-03-06"])
print(len(a), b[0].day_name())
print(px.index[0].day_name())
px.index.month.value_counts().sort_index().head(4)"""),

    ex(1, "Slicing by date",
       r"""With `px` (index = dates): (a) all rows of March 2022 (`"2022-03"`), (b) from 1 April to 15 April 2022 inclusive,
(c) the last row of each month (without resample: via `groupby` on the period).""",
       r"""a = px.loc["2022-03"]
b = px.loc["2022-04-01":"2022-04-15"]
c = px.groupby(px.index.to_period("M")).tail(1)
print(len(a), len(b), len(c))
b.head(3)""",
       "Partial-string slicing (`'2022-03'`) on a sorted DatetimeIndex is one of pandas' big comforts."),

    ex(1, "shift, diff, pct_change",
       r"""For `AAPL`: (a) simple daily return in two ways (`pct_change` and `px / px.shift(1) - 1`); (b) log return; (c) 5-day return;
(d) the **next day's return** (`shift(-1)`) aligned on each date.""",
       r"""p = px["AAPL"]
r1 = p.pct_change()
r2 = p / p.shift(1) - 1
print(np.allclose(r1.dropna(), r2.dropna()))
lr = np.log(p).diff()
r5 = p.pct_change(5)
next_ret = r1.shift(-1)        # information from the future: used as TARGET (never as a feature!)
pd.DataFrame({"r1": r1, "log": lr, "r5": r5, "next": next_ret}).head(7).round(4)"""),

    ex(1, "resample: change frequency",
       r"""On `px["AAPL"]`: (a) last price of each month (`resample("ME").last()`), (b) weekly mean, (c) monthly OHLC.""",
       r"""p = px["AAPL"]
a = p.resample("ME").last()
b = p.resample("W").mean()
c = p.resample("ME").ohlc()
print(a.head(3).round(2).to_dict())
c.head(3)""",
       "pandas ≥ 2.2 aliases: `'ME'` (month end), `'MS'` (month start), `'QE'`, `'YE'`, `'h'`, `'min'`. The old `'M'`, `'H'` are removed."),

    ex(1, "Basic rolling",
       r"""For all tickers: (a) 20-day moving average, (b) 20-day rolling volatility (standard deviation) of the **returns**, annualized, (c) why are the first 19 rows NaN?
How to get a value from 5 observations onward?""",
       r"""ma20 = px.rolling(20).mean()
vol20 = ret.rolling(20).std() * np.sqrt(252)
ma20_min5 = px.rolling(20, min_periods=5).mean()
print(ma20.isna().sum().iloc[0], ma20_min5.isna().sum().iloc[0])
vol20.dropna().head(3).round(3)"""),

    ex(2, "expanding and ewm",
       r"""For `AAPL`: (a) mean return accumulated up to each date (`expanding().mean()`), (b) running max of the price, (c) exponential moving average (span = 20),
(d) EWMA volatility of the returns (halflife = 10 days).""",
       r"""p, r = px["AAPL"], ret["AAPL"]
exp_mean = r.expanding().mean()
cummax = p.cummax()
ema20 = p.ewm(span=20, adjust=False).mean()
ewvol = r.ewm(halflife=10).std()
pd.DataFrame({"px": p, "ema20": ema20}).tail(3).round(2)""",
       "`ewm(span=N)` ↔ `alpha = 2/(N+1)`. `halflife`: time for the weight to be divided by 2."),

    ex(2, "Calendar: asfreq and reindex on calendar days",
       r"""`px` only has business days. (a) Reindex it onto **all calendar days** with ffill (`asfreq("D", method="ffill")`).
(b) How many more rows? (c) What is the date of the last trading session of **each month** (via `resample`)?""",
       r"""cal = px.asfreq("D", method="ffill")
print(len(px), "->", len(cal))
last_td = px.index.to_series().resample("ME").last()
last_td.head(3)"""),

    ex(2, "Calendar offsets and business days",
       r"""(a) What is the date 5 business days after 2024-03-27? (b) First and last business day of each month of 2024-Q1?
(c) Number of business days between 2024-01-01 and 2024-12-31 (use `np.busday_count` or `bdate_range`).""",
       r"""from pandas.tseries.offsets import BDay, BMonthEnd, BMonthBegin
a = pd.Timestamp("2024-03-27") + BDay(5)
firsts = pd.date_range("2024-01-01", "2024-03-31", freq="BMS")
lasts = pd.date_range("2024-01-01", "2024-03-31", freq="BME")
n = len(pd.bdate_range("2024-01-01", "2024-12-31"))
print(a.date(), firsts.date.tolist(), lasts.date.tolist(), n)""",
       "No holiday calendar by default: for real trading, use `CustomBusinessDay(holidays=...)`."),

    ex(2, "Monthly returns and year × month table",
       r"""For `AAPL`: compute the monthly returns (from month-end prices), then a table with **months as columns** and **years as rows**.""",
       r"""m = px["AAPL"].resample("ME").last().pct_change().dropna()
tab = m.to_frame("ret").assign(year=m.index.year, month=m.index.month).pivot(index="year", columns="month", values="ret")
tab.round(3)"""),

    ex(2, "Rolling with a time window",
       r"""On `alloc` (one allocation, `A00`, indexed by date): (a) rolling sum of the returns over the **last 7 calendar days** (`rolling("7D")`),
(b) comparison with `rolling(5)` on business days, (c) 5-day compounded return: `(1+r).rolling(5).apply(np.prod) - 1`.""",
       r"""a0 = alloc[alloc["alloc"] == "A00"].set_index("date")["ret"]
time_win = a0.rolling("7D").sum()
count_win = a0.rolling(5).sum()
comp5 = (1 + a0).rolling(5).apply(np.prod, raw=True) - 1
pd.DataFrame({"7D": time_win, "5obs": count_win, "comp5": comp5}).iloc[4:8].round(4)""",
       "Window in **observations** (`rolling(5)`) vs in **duration** (`rolling('7D')`): the latter handles gaps/holidays."),

    ex(3, "Resample per group",
       r"""On `alloc`: **monthly** compounded return of each allocation, with `groupby` + `resample("ME")` (formula `prod(1+r) - 1`). Result: index = month, columns = allocations.""",
       r"""a = alloc.set_index("date")
monthly = a.groupby("alloc")["ret"].resample("ME").apply(lambda s: (1 + s).prod() - 1).unstack(0)
print(monthly.shape)
monthly.iloc[:3, :4].round(4)"""),

    ex(3, "Time zones",
       r"""```python
ts = pd.Series(range(3), index=pd.to_datetime(["2024-03-29 15:30", "2024-03-29 16:00", "2024-03-29 16:30"]))
```
(a) Localize the index to `Europe/Paris`. (b) Convert to `America/New_York`. (c) What is the difference in hours? (d) Keep only the rows at NY local time between 09:30 and 16:00 with `between_time`.""",
       r"""ts = pd.Series(range(3), index=pd.to_datetime(["2024-03-29 15:30", "2024-03-29 16:00", "2024-03-29 16:30"]))
paris = ts.tz_localize("Europe/Paris")
ny = paris.tz_convert("America/New_York")
print(ny.index[0] - paris.index[0], ny.index.tz)             # same instant: difference = 0
print(ny.index[0].hour - paris.index[0].hour)              # wall-clock hour: -5 (depends on DST)
ny.between_time("09:30", "16:00")""",
       "`tz_localize` = **attach** a time zone to naive dates; `tz_convert` = **change** time zone. They are not interchangeable."),

    ex(3, "Lagged features for a model",
       r"""For each ticker, build a feature DataFrame to predict the **sign of the next day's return**: `ret_lag1 ... ret_lag5`, `vol_20` (20-day rolling standard deviation of the returns, shifted by one day to avoid look-ahead),
and the target `y = sign(ret_{t+1})`. Long format (columns `date, ticker, ret_lag1..5, vol_20, y`), no NaN.""",
       r"""frames = []
for t in ret.columns:
    r = ret[t]
    f = pd.concat({f"ret_lag{k}": r.shift(k - 1) for k in range(1, 6)}, axis=1)   # lag1 = return of day t
    f["vol_20"] = r.rolling(20).std()
    f["y"] = np.sign(r.shift(-1))
    f["ticker"] = t
    frames.append(f.dropna())
data = pd.concat(frames).reset_index()
print(data.shape, data["y"].value_counts(normalize=True).round(2).to_dict())
data.head(3)""",
       "Here all features are known at the close of `t` (return of `t` included) and the target is the return of `t+1`: no leak. Always check the shift."),

    ex(3, "Drawdown",
       r"""For each ticker of `px`: (a) the **drawdown** series `px / px.cummax() - 1`, (b) the **max drawdown** and (c) the date it is reached.""",
       r"""dd = px / px.cummax() - 1
mdd = dd.min()
mdd_date = dd.idxmin()
pd.DataFrame({"max_dd": mdd.round(3), "date": mdd_date})""",
       "Max drawdown = `(px / px.cummax() - 1).min()`: know how to write it from memory."),

    ex(4, "Duration of the longest drawdown",
       r"""For each ticker: the **number of consecutive days** (observations) spent below a previous peak, maximum over the period. Hint: `under = dd < 0`, number the blocks with `(under != under.shift()).cumsum()`.""",
       r"""dd = px / px.cummax() - 1

def longest_underwater(s):
    under = s < 0
    block = (under != under.shift()).cumsum()
    run = under.groupby(block).cumsum()          # current length of the underwater run (0 outside a run)
    return run.max()

res = dd.apply(longest_underwater)
res""",
       "`groupby(block).cumsum()` on a boolean = counter of consecutive days. Compare with the \"sign streak\" pattern."),

    ex(4, "Aligning two calendars",
       r"""```python
us = pd.Series(range(5), index=pd.to_datetime(["2024-07-02", "2024-07-03", "2024-07-05", "2024-07-08", "2024-07-09"]), name="us")
eu = pd.Series(range(5), index=pd.to_datetime(["2024-07-02", "2024-07-03", "2024-07-04", "2024-07-05", "2024-07-08"]), name="eu")
```
(July 4 is a US holiday.) (a) Align both series on the **union** of dates propagating the last known value; (b) on the **intersection**
(common dates); (c) keeping the EU calendar and taking the last known US value (`reindex` + `ffill`).""",
       r"""us = pd.Series(range(5), index=pd.to_datetime(["2024-07-02", "2024-07-03", "2024-07-05", "2024-07-08", "2024-07-09"]), name="us")
eu = pd.Series(range(5), index=pd.to_datetime(["2024-07-02", "2024-07-03", "2024-07-04", "2024-07-05", "2024-07-08"]), name="eu")
union = pd.concat([us, eu], axis=1, sort=True).ffill()
inter = pd.concat([us, eu], axis=1, join="inner")
on_eu = us.reindex(eu.index, method="ffill").to_frame().join(eu)
print(len(union), len(inter))
on_eu""",
       "When two markets don't share the same calendar: `reindex(method='ffill')` on the reference calendar. Watch the closing time (possible information leak)."),
]
