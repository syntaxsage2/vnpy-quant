"""
下载增强数据：日线行情 + 估值指标 + 换手率 + 行业分类
数据源：BaoStock
输出：research_lab/daily_enhanced/ (Parquet)
      research_lab/industry.parquet (行业分类表)
"""

import baostock as bs
import pandas as pd
import polars as pl
from pathlib import Path
import time
import sys

# ============ 配置 ============
START_DATE = "2023-01-01"
END_DATE = "2026-03-24"
OUTPUT_DIR = Path("e:/15py/vnpy/research_lab/daily_enhanced")
INDUSTRY_PATH = Path("e:/15py/vnpy/research_lab/industry.parquet")
# ==============================

# K线字段：行情 + 估值 + 换手率
KLINE_FIELDS = (
    "date,open,high,low,close,volume,amount,"
    "turn,pctChg,"           # 换手率, 涨跌幅
    "peTTM,pbMRQ,psTTM,pcfNcfTTM,"  # PE/PB/PS/PCF
    "isST"                   # 是否ST
)


def convert_code(bs_code: str) -> str:
    """sh.600000 -> 600000.SSE"""
    parts = bs_code.split(".")
    ex = "SSE" if parts[0] == "sh" else "SZSE"
    return f"{parts[1]}.{ex}"


def get_zz500_stocks() -> list[str]:
    """获取中证500成分股"""
    print("[1/3] Getting CSI 500 constituents...")
    rs = bs.query_zz500_stocks()
    stocks = []
    while (rs.error_code == '0') and rs.next():
        stocks.append(rs.get_row_data()[1])
    print(f"      {len(stocks)} stocks")
    return stocks


def download_industry(stocks: list[str]) -> pl.DataFrame:
    """下载行业分类"""
    print("[2/3] Downloading industry classification...")
    rows = []
    for code in stocks:
        rs = bs.query_stock_industry(code=code)
        while (rs.error_code == '0') and rs.next():
            row = rs.get_row_data()
            rows.append(row)

    if not rows:
        print("      No industry data!")
        return pl.DataFrame()

    # 字段: updateDate, code, code_name, industry, industryClassification
    df = pd.DataFrame(rows, columns=rs.fields)
    pl_df = pl.DataFrame({
        "symbol": [convert_code(c) for c in df["code"]],
        "stock_name": df["code_name"].tolist(),
        "industry": df["industry"].tolist(),
        "industry_class": df["industryClassification"].tolist(),
    })

    pl_df.write_parquet(INDUSTRY_PATH)
    print(f"      Saved: {INDUSTRY_PATH}")

    # 行业分布
    dist = pl_df.group_by("industry").len().sort("len", descending=True)
    for row in dist.head(10).iter_rows(named=True):
        print(f"        {row['industry']:12s}: {row['len']} stocks")
    if len(dist) > 10:
        print(f"        ... and {len(dist) - 10} more industries")

    return pl_df


def download_stock_daily(code: str, start: str, end: str) -> pd.DataFrame | None:
    """下载单只股票日线 + 估值"""
    rs = bs.query_history_k_data_plus(
        code,
        KLINE_FIELDS,
        start_date=start,
        end_date=end,
        frequency="d",
        adjustflag="2",  # 前复权
    )

    if rs.error_code != '0':
        return None

    data_list = []
    while rs.next():
        data_list.append(rs.get_row_data())

    if not data_list:
        return None

    return pd.DataFrame(data_list, columns=rs.fields)


def save_to_parquet(df: pd.DataFrame, vt_symbol: str, output_dir: Path):
    """保存为 Parquet"""
    # 数值列
    float_cols = ["open", "high", "low", "close", "volume", "amount",
                  "turn", "pctChg", "peTTM", "pbMRQ", "psTTM", "pcfNcfTTM"]

    for col in float_cols:
        df[col] = df[col].replace("", "0").astype(float)

    # isST 列
    df["isST"] = df["isST"].replace("", "0").astype(int)

    pl_df = pl.DataFrame({
        "datetime": pd.to_datetime(df["date"]),
        "open": df["open"].values,
        "high": df["high"].values,
        "low": df["low"].values,
        "close": df["close"].values,
        "volume": df["volume"].values,
        "turnover": df["amount"].values,      # 成交额
        "turn_rate": df["turn"].values,        # 换手率 (%)
        "pct_change": df["pctChg"].values,     # 涨跌幅 (%)
        "pe_ttm": df["peTTM"].values,          # 动态PE
        "pb_mrq": df["pbMRQ"].values,          # 市净率
        "ps_ttm": df["psTTM"].values,          # 市销率
        "pcf_ttm": df["pcfNcfTTM"].values,     # 市现率
        "is_st": df["isST"].values,            # 是否ST
        "open_interest": [0.0] * len(df),
    })

    pl_df.write_parquet(output_dir / f"{vt_symbol}.parquet")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Login
    lg = bs.login()
    if lg.error_code != '0':
        print(f"Login failed: {lg.error_msg}")
        sys.exit(1)
    print("BaoStock connected\n")

    # Get stock list
    stocks = get_zz500_stocks()
    if not stocks:
        bs.logout()
        sys.exit(1)

    # Download industry
    download_industry(stocks)

    # Download daily data
    print(f"\n[3/3] Downloading daily data + valuations...")
    print(f"      {len(stocks)} stocks, {START_DATE} -> {END_DATE}")
    print(f"      Fields: {KLINE_FIELDS}\n")

    ok, fail = 0, 0
    t0 = time.time()

    for i, code in enumerate(stocks):
        vt = convert_code(code)
        df = download_stock_daily(code, START_DATE, END_DATE)

        if df is not None and len(df) > 0:
            save_to_parquet(df, vt, OUTPUT_DIR)
            ok += 1
            if (i + 1) % 50 == 0:
                print(f"      [{i+1}/{len(stocks)}] {vt} - {len(df)} rows")
        else:
            fail += 1
            print(f"      [{i+1}/{len(stocks)}] {vt} - FAILED")

    elapsed = time.time() - t0
    bs.logout()

    print(f"\n{'='*50}")
    print(f"Done! {ok} ok, {fail} fail, {elapsed:.0f}s")
    print(f"Data dir: {OUTPUT_DIR}")
    print(f"Industry: {INDUSTRY_PATH}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
