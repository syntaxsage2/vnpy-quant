"""
下载中证1000成分股3年日线数据，存入 vnpy AlphaLab (Parquet 格式)
数据源：BaoStock（免费、不封IP）
"""

import baostock as bs
import pandas as pd
import polars as pl
from pathlib import Path
from datetime import datetime
import time
import sys


# ============ 配置 ============
START_DATE = "2023-01-01"
END_DATE = "2026-03-24"
OUTPUT_DIR = Path("e:/15py/vnpy/research_lab/daily")  # vnpy AlphaLab 日线目录
# ==============================


def get_csi1000_stocks() -> list[str]:
    """获取中证1000最新成分股列表"""
    print("📋 正在获取中证1000成分股列表...")
    rs = bs.query_zz500_stocks()  # BaoStock 暂无直接的中证1000接口

    # 用中证1000指数成分股接口
    # BaoStock 支持通过 query_stock_industry 等获取
    # 更好的方式：直接查询中证1000指数(000852)的成分股
    rs = bs.query_hs300_stocks()  # 先测试用沪深300

    stocks = []
    while (rs.error_code == '0') and rs.next():
        row = rs.get_row_data()
        stocks.append(row[1])  # code 字段

    print(f"   获取到 {len(stocks)} 只成分股")
    return stocks


def get_zz1000_stocks_from_index() -> list[str]:
    """
    通过查询中证全指成分，筛选中证1000
    BaoStock 没有直接的中证1000成分接口，
    我们先用沪深300 + 中证500之外的股票来近似，
    或者直接获取所有A股中市值排名501-1500的股票。

    简化方案：先下载中证500成分股作为测试（BaoStock 有直接接口）
    """
    print("📋 正在获取中证500成分股列表（作为中小盘测试集）...")
    rs = bs.query_zz500_stocks()

    stocks = []
    while (rs.error_code == '0') and rs.next():
        row = rs.get_row_data()
        stocks.append(row[1])  # code 字段: sh.600000 格式

    print(f"   获取到 {len(stocks)} 只成分股")
    return stocks


def download_stock_daily(code: str, start: str, end: str) -> pd.DataFrame | None:
    """下载单只股票日线数据"""
    rs = bs.query_history_k_data_plus(
        code,
        "date,open,high,low,close,volume,amount",
        start_date=start,
        end_date=end,
        frequency="d",
        adjustflag="2"  # 前复权
    )

    if rs.error_code != '0':
        print(f"   ❌ {code} 下载失败: {rs.error_msg}")
        return None

    data_list = []
    while rs.next():
        data_list.append(rs.get_row_data())

    if not data_list:
        return None

    df = pd.DataFrame(data_list, columns=rs.fields)
    return df


def convert_code_to_vt_symbol(bs_code: str) -> str:
    """
    BaoStock 格式 sh.600000 → vnpy 格式 600000.SSE
    BaoStock 格式 sz.000001 → vnpy 格式 000001.SZSE
    """
    parts = bs_code.split(".")
    exchange = parts[0]
    symbol = parts[1]

    if exchange == "sh":
        return f"{symbol}.SSE"
    elif exchange == "sz":
        return f"{symbol}.SZSE"
    else:
        return f"{symbol}.{exchange.upper()}"


def save_to_parquet(df: pd.DataFrame, vt_symbol: str, output_dir: Path):
    """将数据保存为 Parquet 格式（与 vnpy AlphaLab 兼容）"""
    # 处理空字符串（停牌日）
    for col in ["open", "high", "low", "close", "volume", "amount"]:
        df[col] = df[col].replace("", "0")

    # 转换列类型
    pl_df = pl.DataFrame({
        "datetime": pd.to_datetime(df["date"]),
        "open": df["open"].astype(float),
        "high": df["high"].astype(float),
        "low": df["low"].astype(float),
        "close": df["close"].astype(float),
        "volume": df["volume"].astype(float),
        "turnover": df["amount"].astype(float),  # BaoStock 的 amount = 成交额
        "open_interest": [0.0] * len(df),  # 股票没有持仓量
    })

    file_path = output_dir / f"{vt_symbol}.parquet"
    pl_df.write_parquet(file_path)


def main():
    # 创建输出目录
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 登录 BaoStock
    print("🔗 正在连接 BaoStock 服务器...")
    lg = bs.login()
    if lg.error_code != '0':
        print(f"❌ 登录失败: {lg.error_msg}")
        sys.exit(1)
    print(f"✅ 登录成功！\n")

    # 获取成分股列表
    stocks = get_zz1000_stocks_from_index()

    if not stocks:
        print("❌ 未获取到成分股，退出")
        bs.logout()
        sys.exit(1)

    # 批量下载
    print(f"\n🚀 开始下载 {len(stocks)} 只股票的日线数据")
    print(f"   时间范围: {START_DATE} → {END_DATE}")
    print(f"   保存目录: {OUTPUT_DIR}\n")

    success_count = 0
    fail_count = 0
    start_time = time.time()

    for i, code in enumerate(stocks):
        vt_symbol = convert_code_to_vt_symbol(code)
        progress = f"[{i+1}/{len(stocks)}]"

        # 下载
        df = download_stock_daily(code, START_DATE, END_DATE)

        if df is not None and len(df) > 0:
            save_to_parquet(df, vt_symbol, OUTPUT_DIR)
            success_count += 1
            print(f"   {progress} ✅ {vt_symbol} - {len(df)} 条数据")
        else:
            fail_count += 1
            print(f"   {progress} ⚠️  {vt_symbol} - 无数据")

    # 完成
    elapsed = time.time() - start_time
    bs.logout()

    print(f"\n{'='*50}")
    print(f"📊 下载完成！")
    print(f"   成功: {success_count} 只")
    print(f"   失败: {fail_count} 只")
    print(f"   耗时: {elapsed:.1f} 秒")
    print(f"   数据目录: {OUTPUT_DIR}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
