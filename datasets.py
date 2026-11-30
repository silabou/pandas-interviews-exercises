"""Synthetic (deterministic) datasets for the pandas exercises.

All generators use a fixed seed: you always get the same data,
and the solutions are reproducible.
"""
import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- HR / classic
def employees(n: int = 60) -> pd.DataFrame:
    """HR table: emp_id, name, dept, city, salary, age, hire_date, manager_id, rating (NaNs possible)."""
    rng = np.random.default_rng(0)
    depts = ["Quant", "Tech", "Risk", "Sales", "HR"]
    cities = ["Paris", "London", "NYC", "Hong Kong"]
    first = ["Alice", "Bob", "Chloe", "David", "Emma", "Farid", "Gaia", "Hugo", "Ines", "Jules",
             "Kenji", "Lea", "Marc", "Nina", "Omar", "Paul", "Quentin", "Rita", "Sami", "Tina"]
    last = ["Martin", "Durand", "Smith", "Chen", "Rossi", "Khan"]
    df = pd.DataFrame({
        "emp_id": np.arange(1, n + 1),
        "name": [f"{first[i % len(first)]} {last[(i * 7) % len(last)]}" for i in range(n)],
        "dept": rng.choice(depts, n, p=[0.3, 0.3, 0.15, 0.15, 0.1]),
        "city": rng.choice(cities, n),
        "age": rng.integers(23, 60, n),
        "hire_date": pd.to_datetime("2015-01-01") + pd.to_timedelta(rng.integers(0, 3000, n), unit="D"),
    })
    base = df["dept"].map({"Quant": 110, "Tech": 90, "Risk": 85, "Sales": 80, "HR": 60}).to_numpy()
    df["salary"] = (base * 1000 + rng.normal(0, 12000, n) + (df["age"] - 23) * 900).round(-2).astype(int)
    df["rating"] = rng.choice([1.0, 2.0, 3.0, 4.0, 5.0], n, p=[0.05, 0.15, 0.4, 0.3, 0.1])
    df.loc[rng.choice(n, 8, replace=False), "rating"] = np.nan
    mgr = rng.integers(1, 11, n).astype(float)
    mgr[:10] = np.nan  # the first 10 are managers without a manager
    df["manager_id"] = mgr
    return df[["emp_id", "name", "dept", "city", "age", "hire_date", "salary", "rating", "manager_id"]]


# --------------------------------------------------------------------------- e-commerce (merge / groupby)
def customers() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    n = 40
    return pd.DataFrame({
        "customer_id": np.arange(100, 100 + n),
        "segment": rng.choice(["retail", "pro", "vip"], n, p=[0.6, 0.3, 0.1]),
        "country": rng.choice(["FR", "UK", "US", "HK"], n),
        "signup": pd.to_datetime("2022-01-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D"),
    })


def products() -> pd.DataFrame:
    return pd.DataFrame({
        "product_id": ["P1", "P2", "P3", "P4", "P5", "P6"],
        "category": ["Books", "Books", "Tech", "Tech", "Home", "Home"],
        "unit_price": [12.5, 30.0, 199.0, 59.9, 25.0, 80.0],
    })


def orders(n: int = 400) -> pd.DataFrame:
    """Orders. Some customer_ids do not exist in customers() (deleted customers)."""
    rng = np.random.default_rng(2)
    df = pd.DataFrame({
        "order_id": np.arange(1, n + 1),
        "customer_id": rng.integers(98, 145, n),  # 98, 99 and 140-144 are absent from customers
        "product_id": rng.choice(["P1", "P2", "P3", "P4", "P5", "P6"], n),
        "qty": rng.integers(1, 6, n),
        "order_date": pd.to_datetime("2023-01-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D"),
    })
    df["discount"] = rng.choice([0.0, 0.05, 0.1, np.nan], n, p=[0.5, 0.2, 0.1, 0.2])
    return df.sort_values("order_date").reset_index(drop=True).assign(order_id=lambda d: np.arange(1, n + 1))


# --------------------------------------------------------------------------- messy data
def messy() -> pd.DataFrame:
    """Deliberately dirty table for the cleaning exercises."""
    return pd.DataFrame({
        "name": ["  alice DUPONT", "Bob martin ", "CHLOE  Smith", "alice DUPONT", "David Chen", None, "emma rossi"],
        "salary": ["52,000", "61000", "n/a", "52,000", "-999", "47 500", "70000"],
        "joined": ["2020-01-15", "15/02/2021", "2021-03-01", "2020-01-15", "2019-12-31", "2022-07-04", "not a date"],
        "email": ["alice@acme.com", "bob@gmail.com", "chloe@ACME.com", "alice@acme.com", "david@globex.com", "x@y.com", None],
        "score": [3.5, np.nan, 4.0, 3.5, 2.0, 5.0, np.nan],
    })


# --------------------------------------------------------------------------- markets / quant
TICKERS = ["AAPL", "MSFT", "JPM", "GS", "XOM", "CVX", "PFE", "JNJ"]
SECTORS = {"AAPL": "Tech", "MSFT": "Tech", "JPM": "Fin", "GS": "Fin",
           "XOM": "Energy", "CVX": "Energy", "PFE": "Health", "JNJ": "Health"}


def prices_wide(n_days: int = 300, seed: int = 3) -> pd.DataFrame:
    """Closing prices (business days), DatetimeIndex 'date', one column per ticker."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n_days, name="date")
    k = len(TICKERS)
    # market factor + sector factor + idiosyncratic
    mkt = rng.normal(0.0004, 0.009, n_days)
    sec_ids = {s: i for i, s in enumerate(sorted(set(SECTORS.values())))}
    sec_f = rng.normal(0, 0.006, (n_days, len(sec_ids)))
    rets = np.empty((n_days, k))
    for j, t in enumerate(TICKERS):
        beta = 0.6 + 0.15 * j
        rets[:, j] = beta * mkt + sec_f[:, sec_ids[SECTORS[t]]] + rng.normal(0, 0.008, n_days)
    start = np.array([150, 300, 140, 350, 70, 110, 45, 165], dtype=float)
    return pd.DataFrame(start * np.exp(np.cumsum(rets, axis=0)), index=dates, columns=TICKERS).round(2)


def prices_long(n_days: int = 300) -> pd.DataFrame:
    """Long format: date, ticker, close, volume."""
    px = prices_wide(n_days)
    rng = np.random.default_rng(4)
    long = px.stack().rename("close").reset_index().rename(columns={"level_1": "ticker"})
    long.columns = ["date", "ticker", "close"]
    long["volume"] = rng.integers(1_000, 50_000, len(long)) * 100
    return long


def sectors() -> pd.DataFrame:
    return pd.DataFrame({"ticker": list(SECTORS), "sector": list(SECTORS.values()),
                         "country": ["US", "US", "US", "US", "US", "US", "US", "US"]})


def allocations(n_days: int = 250, n_alloc: int = 12) -> pd.DataFrame:
    """Long format (data-challenge style): one row = (date, alloc) with the daily return, turnover and liquidity.

    Columns: date, alloc, ret, turnover, volume_w.
    """
    rng = np.random.default_rng(5)
    dates = pd.bdate_range("2023-01-02", periods=n_days, name="date")
    rows = []
    for a in range(n_alloc):
        drift = rng.normal(0.0002, 0.0004)
        vol = rng.uniform(0.004, 0.012)
        ret = rng.normal(drift, vol, n_days)
        rows.append(pd.DataFrame({
            "date": dates, "alloc": f"A{a:02d}", "ret": ret,
            "turnover": np.abs(rng.normal(0.15, 0.05, n_days)),
            "volume_w": rng.lognormal(10, 0.5, n_days),
        }))
    return pd.concat(rows, ignore_index=True)


def trades_quotes():
    """Two tables for merge_asof: trades (timestamped) and quotes."""
    rng = np.random.default_rng(6)
    t0 = pd.Timestamp("2024-03-01 09:30:00")
    quotes = []
    for tk in ["AAA", "BBB"]:
        ts = t0 + pd.to_timedelta(np.sort(rng.integers(0, 600, 30)), unit="s")
        bid = 100 + np.cumsum(rng.normal(0, 0.05, 30))
        quotes.append(pd.DataFrame({"time": ts, "ticker": tk, "bid": bid.round(2), "ask": (bid + 0.04).round(2)}))
    quotes = pd.concat(quotes).sort_values("time").reset_index(drop=True)
    tr_ts = t0 + pd.to_timedelta(np.sort(rng.integers(0, 600, 12)), unit="s")
    trades = pd.DataFrame({"time": tr_ts, "ticker": rng.choice(["AAA", "BBB"], 12),
                           "price": (100 + rng.normal(0, 0.2, 12)).round(2), "qty": rng.integers(1, 10, 12) * 100})
    return trades, quotes
