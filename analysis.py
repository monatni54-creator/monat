"""
Calculations used by the dashboard. Pure pandas/numpy: no Streamlit or Plotly
here, so everything in this file can be tested on its own.
"""
import numpy as np
import pandas as pd

MIN_N = 20          # min priced sales for a district-year median to count
MIN_YEARS = 4       # min valid years needed to estimate a growth trend
PRIMARY = "Primary market"


def detect_window(df):
    """Years that are safe to use for growth: skips a very sparse first year and
    an incomplete last year (the register is filled in with a delay)."""
    yearly = df.groupby("year").size()
    last = int(yearly.index.max())
    prev = yearly.get(last - 1, yearly[last])
    end = last if yearly[last] >= 0.7 * prev else last - 1
    start = int(yearly[yearly >= 0.3 * yearly.median()].index.min())
    return start, end


def trend_growth(series):
    """Average yearly growth in %, from a log-linear fit over all valid years."""
    s = series.dropna()
    s = s[s > 0]
    if len(s) < MIN_YEARS:
        return np.nan
    slope = np.polyfit(s.index.astype(float), np.log(s.values), 1)[0]
    return (np.exp(slope) - 1) * 100


def cagr(series):
    """Compound annual growth in % between the first and last valid year."""
    s = series.dropna()
    if len(s) < 2:
        return np.nan
    span = s.index[-1] - s.index[0]
    return ((s.iloc[-1] / s.iloc[0]) ** (1 / span) - 1) * 100


def adjusted_growth(g, start):
    """Yearly growth in % from individual sales, controlling for apartment size
    and market type."""
    if g["year"].nunique() < MIN_YEARS or len(g) < 100:
        return np.nan
    X = np.column_stack([
        np.ones(len(g)),
        g["year"].to_numpy(float) - start,
        np.log(g["area_m2"].to_numpy(float)),
        (g["market"] == PRIMARY).to_numpy(float),
    ])
    y = np.log(g["price_per_m2"].to_numpy(float))
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    return (np.exp(beta[1]) - 1) * 100


def median_table(p, years):
    """Median price per m2 by district x year (blank where < MIN_N sales),
    plus the matching sales counts."""
    cnt = p.pivot_table(index="district", columns="year",
                        values="price_per_m2", aggfunc="size").reindex(columns=years)
    med = p.pivot_table(index="district", columns="year",
                        values="price_per_m2", aggfunc="median").reindex(columns=years)
    return med.where(cnt >= MIN_N), cnt


def growth_table(p, start, end):
    """Growth metrics per district for the years start..end.
    Returns (summary table, median table, city-wide adjusted growth)."""
    years = list(range(start, end + 1))
    p = p[p["year"].between(start, end)]
    med, _ = median_table(p, years)

    def first_valid(r):
        return r.dropna().iloc[0] if r.notna().any() else np.nan

    def last_valid(r):
        return r.dropna().iloc[-1] if r.notna().any() else np.nan

    first = med.apply(first_valid, axis=1)
    last = med.apply(last_valid, axis=1)

    out = pd.DataFrame(index=med.index)
    out["Sales"] = p.groupby("district").size()
    out["Years with data"] = med.notna().sum(axis=1)
    out["Price/m² first year"] = first
    out["Price/m² last year"] = last
    out["Total growth (%)"] = (last / first - 1) * 100
    out["CAGR (%)"] = med.apply(cagr, axis=1)
    out["Trend growth (%/yr)"] = med.apply(trend_growth, axis=1)
    out["Adjusted growth (%/yr)"] = pd.Series(
        {d: adjusted_growth(g, start) for d, g in p.groupby("district")})

    city_adj = adjusted_growth(p, start)
    out["Vs city (pp)"] = out["Adjusted growth (%/yr)"] - city_adj

    ok = out["Adjusted growth (%/yr)"].dropna()
    if len(ok) >= 6:
        tiers = pd.qcut(ok.rank(method="first"), 3, labels=["Slow", "Medium", "Fast"])
        out["Tier"] = tiers.astype(object)
    else:
        out["Tier"] = np.nan

    out = out.sort_values("Adjusted growth (%/yr)", ascending=False)
    return out, med, city_adj


def build_ai_context(df, price_lo=1_000, price_hi=50_000):
    """Compact text summary of the whole dataset that is sent to the AI assistant.
    Only aggregated numbers - never individual transactions."""
    p = df[df["price_per_m2"].between(price_lo, price_hi)]
    start, end = detect_window(df)
    years_all = sorted(int(y) for y in p["year"].unique())
    parts = [
        f"Dataset: {len(df):,} residential apartment sales in Warsaw, "
        f"{int(df['year'].min())}-{int(df['year'].max())}; {len(p):,} have a usable price "
        f"per m2 ({price_lo:,}-{price_hi:,} PLN). All prices are nominal gross PLN. "
        f"The latest year may be incomplete. Growth rates use {start}-{end}. "
        f"Source: Real Estate Price Register (RCN), Capital City of Warsaw open data."
    ]

    dsum = p.groupby("district").agg(
        sales=("price_per_m2", "size"),
        median_price_per_m2=("price_per_m2", "median"),
        median_price_pln=("price_pln", "median"),
        median_area_m2=("area_m2", "median"),
    ).round(0).sort_values("median_price_per_m2", ascending=False)
    parts.append("DISTRICT SUMMARY (csv)\n" + dsum.to_csv())

    med, _ = median_table(p, years_all)
    parts.append("MEDIAN PRICE PER M2 BY DISTRICT AND YEAR (csv; blank = fewer than "
                 f"{MIN_N} sales)\n" + med.round(0).to_csv())

    if end - start + 1 >= MIN_YEARS:
        g, _, city_adj = growth_table(p, start, end)
        parts.append(
            f"PRICE GROWTH BY DISTRICT {start}-{end} (csv; growth in % per year; "
            f"'Adjusted' controls for apartment size and market type; city-wide "
            f"adjusted growth = {city_adj:.1f}%/yr)\n" + g.round(1).to_csv())

    mk = p.groupby(["year", "market"])["price_per_m2"].median().unstack().round(0)
    parts.append("MEDIAN PRICE PER M2 BY YEAR AND MARKET (csv)\n" + mk.to_csv())

    cnt = df.groupby(["year", "market"]).size().unstack(fill_value=0)
    parts.append("NUMBER OF SALES BY YEAR AND MARKET (csv)\n" + cnt.to_csv())

    for col, title in [("buyer_type", "BUYER"), ("seller_type", "SELLER")]:
        share = (pd.crosstab(df["market"], df[col], normalize="index") * 100).round(1)
        parts.append(f"{title} TYPE SHARE BY MARKET, % (csv)\n" + share.to_csv())

    rooms = (p[p["rooms"].between(1, 6)].groupby("rooms")["price_per_m2"]
             .agg(["size", "median"]).round(0))
    parts.append("SALES AND MEDIAN PRICE PER M2 BY NUMBER OF ROOMS (csv)\n" + rooms.to_csv())

    return "\n\n".join(parts)
