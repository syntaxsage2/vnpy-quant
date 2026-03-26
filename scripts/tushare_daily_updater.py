"""
Tushare 每日数据更新器
======================
按照 paper_trade_data_requirements.md 的数据契约，
从 Tushare Pro API 获取当日增量数据，追加到本地 parquet 文件。

数据通道:
  1. Tushare 原生 API (pro.daily / pro.daily_basic / pro.adj_factor 等)
  2. 转接 API (https://ai-tool.indevs.in/tushare/pro/...) 无限速率

覆盖 5 类数据:
  [执行层] stock_daily.parquet            — 全A日线 + 基本面 + 复权因子
  [研究层] index_daily/000852.SH.parquet  — 中证1000日线 + 成分股
  [研究层] ci_l1_daily.parquet            — 中信一级行业日线 + 成分股
  [研究层] report_rc_daily.parquet        — 卖方盈利预测
  [研究层] sw_l1_daily.parquet            — 申万一级行业日线 (可选)

使用方式:
  1. 安装依赖: pip install tushare polars pyarrow requests
  2. 运行: python scripts/tushare_daily_updater.py
  3. 也可指定日期: python scripts/tushare_daily_updater.py --date 20260324
  4. 只更新执行层: python scripts/tushare_daily_updater.py --exec-only
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import requests
try:
    import tushare as ts
except ModuleNotFoundError:  # pragma: no cover - exercised in environments without tushare installed
    ts = None

# ==================== 配置 ====================
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"

# Tushare 原生 API Token
TUSHARE_TOKEN = "009c49c7abe2f2bd16c823d4d8407f7e7fcbbc1883bf50eaae90ae5f"

# 转接 API (无限速率, 适合批量拉取实时数据)
PROXY_BASE = "https://ai-tool.indevs.in/tushare/pro"
PROXY_API_KEY = "huanghanchi"

# 文件路径
STOCK_DAILY_PATH = DATA_DIR / "stock_daily.parquet"
CSI1000_PATH = DATA_DIR / "index_daily" / "000852.SH.parquet"
CI_L1_PATH = DATA_DIR / "ci_l1_daily.parquet"
REPORT_RC_PATH = DATA_DIR / "report_rc_daily.parquet"
SW_L1_PATH = DATA_DIR / "sw_l1_daily.parquet"

# 指数列表 (需要更新的)
INDEX_LIST = [
    "000001.SH", "000016.SH", "000300.SH", "000852.SH",
    "000905.SH", "000906.SH", "399001.SZ", "399006.SZ",
    "932000.CSI",
]

# 限速设置 (原生 API)
RATE_LIMIT_SLEEP = 0.35  # 每次请求间隔 (秒)

EXECUTION_REQUIRED_FIELDS = [
    "trade_date",
    "ts_code",
    "open",
    "close",
    "up_limit",
    "down_limit",
]

RESEARCH_REQUIRED_FIELDS = [
    "trade_date",
    "ts_code",
    "open",
    "high",
    "low",
    "close",
    "pct_chg",
    "vol",
    "amount",
    "adj_factor",
    "pe_ttm",
    "pb",
    "ps_ttm",
    "turnover_rate_f",
    "total_mv",
    "is_st",
]

REPORT_RC_REQUIRED_FIELDS = ["report_date", "ts_code", "eps", "rating"]
CI_L1_REQUIRED_FIELDS = ["trade_date", "ts_code", "l1_name", "con_codes"]


class UpdaterError(RuntimeError):
    """Raised when the updater should fail closed."""


class ValidationError(UpdaterError):
    """Raised when post-update validation fails."""


# ==================== 工具函数 ====================
def get_today_str():
    """返回今天日期, 格式 YYYYMMDD"""
    return datetime.now().strftime("%Y%m%d")


def date_to_polars(date_str: str):
    """'20260324' -> date object"""
    from datetime import date
    return date(int(date_str[:4]), int(date_str[4:6]), int(date_str[6:8]))


def get_last_date_in_parquet(path: Path, date_col: str = "trade_date") -> str | None:
    """读取 parquet 中最新日期, 返回 YYYYMMDD 或 None"""
    if not path.exists():
        return None
    try:
        df = pl.scan_parquet(path).select(date_col).collect()
        if len(df) == 0:
            return None
        max_date = df[date_col].max()
        if isinstance(max_date, str):
            return max_date.replace("-", "")
        return max_date.strftime("%Y%m%d")
    except Exception as e:
        print(f"  [WARN] 读取 {path} 最新日期失败: {e}")
        return None


def init_tushare():
    """初始化 Tushare Pro API"""
    if ts is None:
        raise UpdaterError("未安装 tushare 包，无法初始化 Tushare Pro API。")
    ts.set_token(TUSHARE_TOKEN)
    pro = ts.pro_api()
    return pro


def proxy_get(api_name: str, params: dict, timeout: int = 60) -> dict:
    """通过转接 API 获取数据 (无限速率)"""
    url = f"{PROXY_BASE}/{api_name}"
    session = requests.Session()
    session.trust_env = False
    resp = session.get(
        url,
        headers={"X-API-Key": PROXY_API_KEY},
        params=params,
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.json()


def proxy_to_polars(api_name: str, params: dict) -> pl.DataFrame:
    """通过转接 API 获取数据并转为 Polars DataFrame"""
    data = proxy_get(api_name, params)
    if not data.get("items"):
        return pl.DataFrame()
    columns = data.get("fields", [])
    items = data.get("items", [])
    df = pl.DataFrame(items, schema=columns, orient="row")
    return df


def _require_non_empty_df(df, api_name: str, trade_date: str):
    """Ensure a required API returns rows for the requested trade date."""
    if df is None:
        raise UpdaterError(f"{api_name} 在 {trade_date} 返回空对象。")
    if len(df) == 0:
        raise UpdaterError(f"{api_name} 在 {trade_date} 无数据。")
    return df


def _atomic_write_parquet(df: pl.DataFrame, path: Path):
    """Write parquet atomically to avoid partial file corruption."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        df.write_parquet(tmp_path)
        tmp_path.replace(path)
    finally:
        try:
            tmp_path.unlink()
        except FileNotFoundError:
            pass


def _validate_columns_present(df: pl.DataFrame, required_columns: list[str], label: str):
    """Ensure a DataFrame contains all required columns."""
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise UpdaterError(f"{label} 缺少必需字段: {missing}")


def _validate_stock_daily_frame(df: pl.DataFrame, trade_date: str):
    """Fail closed if the merged stock_daily slice is incomplete."""
    _validate_columns_present(df, EXECUTION_REQUIRED_FIELDS + RESEARCH_REQUIRED_FIELDS, "stock_daily")
    if df.is_empty():
        raise UpdaterError(f"stock_daily 在 {trade_date} 为空，拒绝写入。")

    null_fields = [col for col in EXECUTION_REQUIRED_FIELDS if df[col].null_count() > 0]
    if null_fields:
        raise UpdaterError(
            f"stock_daily 在 {trade_date} 的执行层字段存在空值: {null_fields}"
        )


def _load_latest_valid_index_members(idx_path: Path, trade_date: str):
    """Load the latest valid constituents not later than the requested trade date."""
    if not idx_path.exists():
        return None, None, None

    trade_day = date_to_polars(trade_date)
    old_idx = pl.read_parquet(idx_path)
    if "con_codes" not in old_idx.columns or "trade_date" not in old_idx.columns:
        return None, None, None

    valid = old_idx.filter(
        pl.col("con_codes").is_not_null()
        & (pl.col("trade_date").cast(pl.Date) <= trade_day)
    )
    if valid.is_empty():
        return None, None, None

    latest_valid = valid.sort("trade_date", descending=True).head(1)
    con_codes = latest_valid["con_codes"].to_list()[0]
    weights = latest_valid["weights"].to_list()[0] if "weights" in latest_valid.columns else None
    trade_value = latest_valid["trade_date"].to_list()[0]
    trade_value = trade_value.date() if hasattr(trade_value, "date") else trade_value
    return con_codes, weights, str(trade_value)


def append_to_parquet(existing_path: Path, new_df: pl.DataFrame,
                      date_col: str = "trade_date",
                      key_cols: list[str] | None = None):
    """
    将新数据追加到 parquet 文件.
    如果 key_cols 不为空, 会按 key_cols 去重 (保留新数据).
    处理 schema 不兼容的情况 (如 List 类型列).
    """
    if new_df is None or len(new_df) == 0:
        print(f"  [SKIP] 无新数据需要追加到 {existing_path.name}")
        return

    if date_col not in new_df.columns:
        raise UpdaterError(f"{existing_path.name} 新数据缺少日期字段 {date_col}")
    if key_cols:
        missing_keys = [col for col in key_cols if col not in new_df.columns]
        if missing_keys:
            raise UpdaterError(f"{existing_path.name} 新数据缺少主键字段: {missing_keys}")

    if existing_path.exists():
        old_df = pl.read_parquet(existing_path)

        # 对齐 schema: 将新数据的列类型转换为与旧数据兼容
        for col in new_df.columns:
            if col in old_df.columns:
                old_type = old_df[col].dtype
                new_type = new_df[col].dtype
                if old_type != new_type:
                    try:
                        new_df = new_df.with_columns(
                            pl.col(col).cast(old_type, strict=True)
                        )
                    except Exception as exc:
                        raise UpdaterError(
                            f"{existing_path.name} 列 {col} 类型不兼容 "
                            f"(old={old_type}, new={new_type})，拒绝写入。"
                        ) from exc

        try:
            if key_cols:
                combined = pl.concat([old_df, new_df], how="diagonal_relaxed")
                combined = combined.unique(subset=key_cols, keep="last")
            else:
                combined = pl.concat([old_df, new_df], how="diagonal_relaxed")
        except Exception as e:
            raise UpdaterError(f"{existing_path.name} 合并 parquet 失败，拒绝降级写入: {e}") from e

        if date_col in combined.columns:
            combined = combined.sort(date_col)
    else:
        combined = new_df.sort(date_col)

    _atomic_write_parquet(combined, existing_path)
    print(f"  [OK] {existing_path.name}: {len(combined):,} 行 "
          f"(新增 {len(new_df):,})")


# ==================== 1. 股票日线数据 ====================
def update_stock_daily(pro, trade_date: str):
    """
    更新 stock_daily.parquet

    需要合并 3 个 Tushare 接口:
    - daily:       OHLCV + pct_chg + change (按 trade_date 批量拉)
    - stk_limit:   涨停/跌停价
    - daily_basic: PE_TTM, PB, PS_TTM, turnover_rate_f, total_mv 等
    - adj_factor:  复权因子
    - stk_surv:    (可选) 如果需要 is_st 标记

    当前策略通过 vol=0 判断停牌, is_st 标记 ST.
    """
    print(f"\n{'='*60}")
    print(f"  [1/5] 更新 stock_daily.parquet  date={trade_date}")
    print(f"{'='*60}")

    # --- 1a. 日线行情 (通过原生 API, 按 trade_date 拉全市场) ---
    print("  [1a] 拉取日线行情 (daily)...")
    try:
        df_daily = pro.daily(trade_date=trade_date)
    except Exception as e:
        raise UpdaterError(f"daily 接口失败: {e}") from e
    if df_daily is None or len(df_daily) == 0:
        print(f"  [INFO] {trade_date} 无日线数据，视为非交易日，跳过后续更新。")
        return {"trade_date": trade_date, "trading_day": False, "rows": 0}
    print(f"  [1a] daily: {len(df_daily)} 只股票")

    time.sleep(RATE_LIMIT_SLEEP)

    # --- 1b. 涨跌停价 ---
    print("  [1b] 拉取涨跌停价 (stk_limit)...")
    try:
        df_limit = _require_non_empty_df(
            pro.stk_limit(
                trade_date=trade_date,
                fields="trade_date,ts_code,up_limit,down_limit",
            ),
            "stk_limit",
            trade_date,
        )
        print(f"  [1b] stk_limit: {len(df_limit)} 行")
    except Exception as e:
        if isinstance(e, UpdaterError):
            raise
        raise UpdaterError(f"stk_limit 接口失败: {e}") from e

    time.sleep(RATE_LIMIT_SLEEP)

    # --- 1c. 基本面指标 ---
    print("  [1c] 拉取基本面 (daily_basic)...")
    try:
        df_basic = _require_non_empty_df(
            pro.daily_basic(
                trade_date=trade_date,
                fields="ts_code,trade_date,turnover_rate,turnover_rate_f,"
                       "volume_ratio,pe,pe_ttm,pb,ps,ps_ttm,"
                       "dv_ratio,dv_ttm,total_share,float_share,"
                       "free_share,total_mv,circ_mv",
            ),
            "daily_basic",
            trade_date,
        )
        print(f"  [1c] daily_basic: {len(df_basic)} 行")
    except Exception as e:
        if isinstance(e, UpdaterError):
            raise
        raise UpdaterError(f"daily_basic 接口失败: {e}") from e

    time.sleep(RATE_LIMIT_SLEEP)

    # --- 1d. 复权因子 ---
    print("  [1d] 拉取复权因子 (adj_factor)...")
    try:
        df_adj = _require_non_empty_df(
            pro.adj_factor(
                trade_date=trade_date,
                fields="ts_code,trade_date,adj_factor",
            ),
            "adj_factor",
            trade_date,
        )
        print(f"  [1d] adj_factor: {len(df_adj)} 行")
    except Exception as e:
        if isinstance(e, UpdaterError):
            raise
        raise UpdaterError(f"adj_factor 接口失败: {e}") from e

    time.sleep(RATE_LIMIT_SLEEP)

    # --- 1e. ST 标记 ---
    print("  [1e] 拉取股票名称判断 ST...")
    is_st_map = {}
    try:
        df_name = pro.bak_daily(
            trade_date=trade_date,
            fields="ts_code,name",
        )
        if df_name is not None and len(df_name) > 0:
            for _, row in df_name.iterrows():
                name = str(row.get("name", ""))
                code = row["ts_code"]
                is_st_map[code] = 1 if ("ST" in name or "st" in name) else 0
            print(f"  [1e] ST 标记: {sum(is_st_map.values())} 只 ST")
        else:
            raise ValueError("bak_daily 无数据")
    except Exception as e:
        # bak_daily 经常延迟，降级为复用已有 is_st 数据
        print(f"  [1e] bak_daily 不可用 ({e})，尝试复用历史 is_st...")
        if STOCK_DAILY_PATH.exists():
            try:
                old_st = pl.read_parquet(STOCK_DAILY_PATH, columns=["ts_code", "is_st", "trade_date"])
                old_st = old_st.sort("trade_date", descending=True).unique("ts_code", keep="first")
                is_st_map = {
                    r["ts_code"]: int(r["is_st"])
                    for r in old_st.iter_rows(named=True)
                    if r["is_st"] is not None
                }
                print(f"  [1e] [FALLBACK] 复用历史 is_st: {sum(is_st_map.values())} 只 ST")
            except Exception:
                print(f"  [1e] [FALLBACK] 历史复用也失败，默认 is_st=0")
        else:
            print(f"  [1e] [FALLBACK] 无历史数据，默认 is_st=0")

    time.sleep(RATE_LIMIT_SLEEP)

    # --- 合并数据 ---
    print("  [merge] 合并数据...")
    import pandas as pd

    merged = df_daily.copy()

    # 合并涨跌停
    if df_limit is not None:
        # 如果 daily 本身已有 up_limit/down_limit, 则用 stk_limit 的覆盖
        for col in ["up_limit", "down_limit"]:
            if col in merged.columns:
                merged = merged.drop(columns=[col])
        merged = merged.merge(
            df_limit[["ts_code", "trade_date", "up_limit", "down_limit"]],
            on=["ts_code", "trade_date"], how="left"
        )

    # 合并基本面
    if df_basic is not None:
        # 去掉 daily 中已有的同名列
        basic_cols = [c for c in df_basic.columns
                      if c not in merged.columns or c in ["ts_code", "trade_date"]]
        merged = merged.merge(
            df_basic[basic_cols],
            on=["ts_code", "trade_date"], how="left"
        )

    # 合并复权因子
    if df_adj is not None:
        if "adj_factor" in merged.columns:
            merged = merged.drop(columns=["adj_factor"])
        merged = merged.merge(
            df_adj[["ts_code", "trade_date", "adj_factor"]],
            on=["ts_code", "trade_date"], how="left"
        )

    # 添加 is_st 列
    if is_st_map:
        merged["is_st"] = merged["ts_code"].map(is_st_map).fillna(0).astype(int)
    elif "is_st" not in merged.columns:
        merged["is_st"] = 0

    # 转换日期格式: YYYYMMDD -> YYYY-MM-DD (与现有 parquet 兼容)
    if "trade_date" in merged.columns:
        td = merged["trade_date"].astype(str)
        if len(td) > 0 and "-" not in str(td.iloc[0]):
            merged["trade_date"] = pd.to_datetime(td, format="%Y%m%d").dt.date

    # 转 Polars
    pl_new = pl.from_pandas(merged)
    print(f"  [merge] 合并后 {len(pl_new)} 行, {len(pl_new.columns)} 列")
    print(f"  [merge] 列: {list(pl_new.columns)}")

    _validate_stock_daily_frame(pl_new, trade_date)
    append_to_parquet(
        STOCK_DAILY_PATH, pl_new,
        date_col="trade_date",
        key_cols=["trade_date", "ts_code"]
    )
    return {"trade_date": trade_date, "trading_day": True, "rows": len(pl_new)}


# ==================== 2. 指数日线 + 成分股 ====================
def update_index_daily(pro, trade_date: str):
    """
    更新 index_daily/*.parquet

    关键是 000852.SH (CSI1000), 需要:
    - index_daily:  日线行情
    - index_weight: 成分股权重 (包含 con_code)

    成分股信息需要转成 con_codes 列表格式 (与现有 parquet 兼容)
    """
    print(f"\n{'='*60}")
    print(f"  [2/5] 更新指数日线  date={trade_date}")
    print(f"{'='*60}")

    import pandas as pd

    pending_writes = []

    for idx_code in INDEX_LIST:
        idx_path = DATA_DIR / "index_daily" / f"{idx_code}.parquet"
        print(f"\n  --- {idx_code} ---")

        # 2a. 指数日线行情
        try:
            df_idx = _require_non_empty_df(
                pro.index_daily(ts_code=idx_code, trade_date=trade_date),
                f"{idx_code} index_daily",
                trade_date,
            )
            print(f"  index_daily: {len(df_idx)} 行")
        except Exception as e:
            if isinstance(e, UpdaterError):
                raise
            raise UpdaterError(f"{idx_code} index_daily 失败: {e}") from e

        time.sleep(RATE_LIMIT_SLEEP)

        # 2b. 基本面数据 (仅大盘指数有)
        try:
            df_idx_basic = pro.index_dailybasic(
                ts_code=idx_code, trade_date=trade_date,
                fields="ts_code,trade_date,total_mv,float_mv,total_share,"
                       "float_share,free_share,turnover_rate,turnover_rate_f,"
                       "pe,pe_ttm,pb"
            )
            if df_idx_basic is not None and len(df_idx_basic) > 0:
                for col in df_idx_basic.columns:
                    if col not in ("ts_code", "trade_date") and col not in df_idx.columns:
                        df_idx[col] = df_idx_basic[col].values
                print(f"  index_dailybasic: 合并成功")
        except Exception as e:
            print(f"  [INFO] {idx_code} index_dailybasic 不可用: {e}")

        time.sleep(RATE_LIMIT_SLEEP)

        # 2c. 成分股 (关键!!!)
        con_codes_list = None  # List[str]
        weights_list = None    # List[float]
        try:
            df_weight = pro.index_weight(
                index_code=idx_code, trade_date=trade_date,
                fields="index_code,con_code,trade_date,weight"
            )
            if df_weight is not None and len(df_weight) > 0:
                con_codes_list = df_weight["con_code"].tolist()
                weights_list = df_weight["weight"].tolist()
                print(f"  index_weight: {len(con_codes_list)} 成分股")
        except Exception as e:
            print(f"  [WARN] {idx_code} index_weight: {e}")

        # 回退: 如果 API 没返回数据, 复用最近一天有效的 con_codes
        if con_codes_list is None:
            try:
                cc, ww, fallback_date = _load_latest_valid_index_members(idx_path, trade_date)
                if cc is not None and len(cc) > 0:
                    con_codes_list = list(cc)
                    if ww is not None and len(ww) > 0:
                        weights_list = list(ww)
                    print(
                        f"  [FALLBACK] 复用最近有效 con_codes: "
                        f"{fallback_date}, {len(con_codes_list)} 成分股"
                    )
            except Exception as e2:
                raise UpdaterError(f"{idx_code} 回退读取失败: {e2}") from e2

        if con_codes_list is None:
            raise UpdaterError(
                f"{idx_code} 在 {trade_date} 无法获取 index_weight，且没有可用历史回退。"
            )

        time.sleep(RATE_LIMIT_SLEEP)

        # 直接用 Polars 构造新行 (避免 pandas -> arrow 类型转换问题)
        try:
            # 读取旧 schema 来确定目标类型
            old_schema = None
            if idx_path.exists():
                old_df = pl.read_parquet(idx_path)
                old_schema = old_df.schema

            # 基础列 (从 tushare pandas DataFrame 取)
            import pandas as pd
            # 转日期
            td_str = df_idx["trade_date"].iloc[0]
            if isinstance(td_str, str) and "-" not in td_str:
                trade_dt = pd.Timestamp(td_str)
            else:
                trade_dt = pd.Timestamp(td_str)

            # 构造 Polars row dict
            row_data = {}
            for col in df_idx.columns:
                val = df_idx[col].iloc[0]
                if col == "trade_date":
                    # 匹配旧 schema: Datetime(ns)
                    row_data[col] = [trade_dt.to_pydatetime()]
                elif pd.isna(val):
                    row_data[col] = [None]
                else:
                    row_data[col] = [val]

            # 添加成分股列
            row_data["con_codes"] = [con_codes_list]
            if weights_list is not None:
                row_data["weights"] = [weights_list]

            pl_new = pl.DataFrame(row_data)

            # 如果旧文件存在, 确保 trade_date 类型匹配
            if old_schema and "trade_date" in old_schema:
                old_td_type = old_schema["trade_date"]
                if pl_new["trade_date"].dtype != old_td_type:
                    pl_new = pl_new.with_columns(
                        pl.col("trade_date").cast(old_td_type)
                    )

            pending_writes.append((idx_path, pl_new))
        except Exception as e:
            raise UpdaterError(f"{idx_code} 构造新行失败: {e}") from e

    for idx_path, pl_new in pending_writes:
        append_to_parquet(
            idx_path,
            pl_new,
            date_col="trade_date",
            key_cols=["trade_date", "ts_code"],
        )

    return {"trade_date": trade_date, "updated_indices": len(pending_writes)}


# ==================== 3. 中信一级行业 ====================
def update_ci_l1(pro, trade_date: str):
    """
    更新 ci_l1_daily.parquet

    Tushare 接口: ci_daily (中信行业指数日线)
    需要: trade_date, ts_code, OHLCV, con_codes, l1_name

    注意: Tushare 的中信行业接口名可能是 ths_index 或 ci_daily,
    需要验证实际可用的接口名.

    如果原生 API 不可用, 降级为手动维护.
    """
    print(f"\n{'='*60}")
    print(f"  [3/5] 更新中信L1行业  date={trade_date}")
    print(f"{'='*60}")

    import pandas as pd

    # 尝试从 Tushare 获取中信行业日线
    # Tushare 中信行业接口: index_classify + index_daily + index_member
    try:
        # 先获取中信一级行业列表
        df_classify = pro.index_classify(
            level="L1", src="CI",
            fields="index_code,industry_name,level,src"
        )
        if df_classify is None or len(df_classify) == 0:
            print("  [WARN] 无法获取中信行业列表, 保持现有 ci_l1_daily.parquet 不变")
            return {"updated": False, "reason": "classify_empty"}

        print(f"  中信L1行业: {len(df_classify)} 个")
        time.sleep(RATE_LIMIT_SLEEP)

        all_rows = []
        for _, row in df_classify.iterrows():
            ci_code = row["index_code"]
            ci_name = row["industry_name"]

            # 获取行业日线
            try:
                df_ci = pro.index_daily(ts_code=ci_code, trade_date=trade_date)
                if df_ci is None or len(df_ci) == 0:
                    continue
            except Exception:
                continue

            time.sleep(RATE_LIMIT_SLEEP)

            # 获取行业成分股
            try:
                df_member = pro.index_member(
                    index_code=ci_code,
                    fields="index_code,con_code,in_date,out_date"
                )
                if df_member is not None and len(df_member) > 0:
                    # 过滤当前有效的成分
                    td_str = trade_date
                    active = df_member[
                        (df_member["in_date"] <= td_str) &
                        ((df_member["out_date"].isna()) | (df_member["out_date"] >= td_str))
                    ]
                    con_codes = active["con_code"].tolist()
                else:
                    con_codes = []
            except Exception:
                con_codes = []

            time.sleep(RATE_LIMIT_SLEEP)

            # 组装行
            for _, d_row in df_ci.iterrows():
                new_row = d_row.to_dict()
                new_row["l1_name"] = ci_name
                new_row["con_codes"] = con_codes if con_codes else None
                all_rows.append(new_row)

        if all_rows:
            df_result = pd.DataFrame(all_rows)
            if "trade_date" in df_result.columns:
                td = df_result["trade_date"].astype(str)
                if len(td) > 0 and "-" not in str(td.iloc[0]):
                    df_result["trade_date"] = pd.to_datetime(td, format="%Y%m%d").dt.date

            pl_new = pl.from_pandas(df_result)
            append_to_parquet(
                CI_L1_PATH, pl_new,
                date_col="trade_date",
                key_cols=["trade_date", "ts_code"]
            )
            return {"updated": True, "rows": len(pl_new)}
        else:
            print("  [WARN] 未获取到中信L1行业数据, 保持现有文件不变")
            return {"updated": False, "reason": "no_rows"}

    except Exception as e:
        print(f"  [ERROR] 中信L1行业更新失败: {e}")
        print("  [INFO] 建议从网盘增量数据手动更新 ci_l1_daily.parquet")
        return {"updated": False, "reason": str(e)}


# ==================== 4. 卖方盈利预测 ====================
def update_report_rc(pro, trade_date: str):
    """
    更新 report_rc_daily.parquet

    Tushare 接口: report_rc (卖方盈利预测)
    字段: ts_code, name, report_date, report_title, report_type,
          classify, org_name, author_name, quarter,
          op_rt, op_pr, tp, np, eps, pe, rd, roe, ev_ebitda,
          rating, max_price, min_price
    """
    print(f"\n{'='*60}")
    print(f"  [4/5] 更新卖方盈利预测  date={trade_date}")
    print(f"{'='*60}")

    import pandas as pd

    try:
        # report_rc 按 report_date 过滤
        rd = trade_date  # YYYYMMDD
        df_rc = None

        # 先尝试原生 API
        try:
            df_rc = pro.report_rc(
                report_date=rd,
                fields="ts_code,name,report_date,report_title,report_type,"
                       "classify,org_name,author_name,quarter,"
                       "op_rt,op_pr,tp,np,eps,pe,rd,roe,ev_ebitda,"
                       "rating,max_price,min_price"
            )
            print(f"  [原生API] report_rc: {len(df_rc) if df_rc is not None else 0} 条")
        except Exception as native_err:
            err_msg = str(native_err)
            if "最多访问" in err_msg or "每小时" in err_msg or "权限" in err_msg:
                print(f"  [原生API] 限速，切换到转接 API...")
            else:
                raise

        # 原生 API 失败或限速时，回退到转接 API
        if df_rc is None or len(df_rc) == 0:
            try:
                print("  [转接API] 尝试通过 proxy 拉取 report_rc...")
                session = requests.Session()
                session.trust_env = False
                # 转接 API 需要按 report_date 查
                r = session.get(
                    f"{PROXY_BASE}/report_rc",
                    headers={"X-API-Key": PROXY_API_KEY},
                    params={
                        "report_date": rd,
                        "fields": "ts_code,name,report_date,report_title,report_type,"
                                  "classify,org_name,author_name,quarter,"
                                  "op_rt,op_pr,tp,np,eps,pe,rd,roe,ev_ebitda,"
                                  "rating,max_price,min_price"
                    },
                    timeout=60,
                )
                r.raise_for_status()
                proxy_data = r.json()
                rows = proxy_data.get("data", [])
                if rows:
                    df_rc = pd.DataFrame(rows)
                    # 只保留当天的研报
                    if "report_date" in df_rc.columns:
                        df_rc = df_rc[df_rc["report_date"].astype(str).str.replace("-", "") == rd]
                    print(f"  [转接API] report_rc: {len(df_rc)} 条")
                else:
                    print(f"  [转接API] report_rc: 0 条")
            except Exception as proxy_err:
                print(f"  [转接API] 也失败: {proxy_err}")

        if df_rc is None or len(df_rc) == 0:
            print(f"  [INFO] {trade_date} 无新研报 (可能是周末/节假日)")
            time.sleep(RATE_LIMIT_SLEEP)
            return {"updated": False, "rows": 0}

        print(f"  report_rc: {len(df_rc)} 条新研报")

        # 转换日期格式
        if "report_date" in df_rc.columns:
            td = df_rc["report_date"].astype(str)
            if len(td) > 0 and "-" not in str(td.iloc[0]):
                df_rc["report_date"] = pd.to_datetime(td, format="%Y%m%d").dt.date

        pl_new = pl.from_pandas(df_rc)
        append_to_parquet(
            REPORT_RC_PATH, pl_new,
            date_col="report_date",
            key_cols=["report_date", "ts_code", "org_name"]
        )
        time.sleep(RATE_LIMIT_SLEEP)
        return {"updated": True, "rows": len(pl_new)}

    except Exception as e:
        raise UpdaterError(f"report_rc 更新失败: {e}") from e

# ==================== 5. 数据验证 ====================
def validate_update(trade_date: str, exec_only: bool = False):
    """
    按 paper_trade_data_requirements.md §9 验证清单
    检查当日数据是否满足执行层和研究层要求
    """
    print(f"\n{'='*60}")
    print(f"  [5/5] 验证数据  date={trade_date}")
    print(f"{'='*60}")

    td = date_to_polars(trade_date)
    issues = []
    warnings = []

    # 5a. 执行层验证
    print("\n  --- 执行层验证 ---")
    if STOCK_DAILY_PATH.exists():
        df = pl.read_parquet(STOCK_DAILY_PATH)
        # 过滤当天
        day = df.filter(pl.col("trade_date") == td)
        if len(day) == 0:
            issues.append(f"stock_daily 中无 {trade_date} 数据")
        else:
            print(f"  stock_daily: {len(day)} 只股票")

            # 检查必需字段
            exec_fields = ["trade_date", "ts_code", "open", "close",
                          "up_limit", "down_limit"]
            missing = [f for f in exec_fields if f not in day.columns]
            if missing:
                issues.append(f"执行层缺少字段: {missing}")
            else:
                for f in exec_fields:
                    null_count = day[f].null_count()
                    if null_count > 0:
                        issues.append(f"{f} 存在 {null_count} 个空值")
                print(f"  执行层必需字段完整 ✓")

            # 研究层字段
            research_fields = ["pct_chg", "vol", "amount", "adj_factor",
                              "pe_ttm", "pb", "ps_ttm", "turnover_rate_f",
                              "total_mv", "is_st"]
            missing_r = [f for f in research_fields if f not in day.columns]
            if missing_r:
                issues.append(f"研究层缺少字段: {missing_r}")
            else:
                print(f"  研究层字段完整 ✓")
                for f in research_fields:
                    null_pct = day[f].null_count() / len(day)
                    if null_pct > 0.1:
                        warnings.append(f"{f} null 比例 {null_pct:.1%}")
    else:
        issues.append(f"stock_daily.parquet 不存在!")

    if not exec_only:
        # 5b. CSI1000 成分股
        print("\n  --- CSI1000 验证 ---")
        if CSI1000_PATH.exists():
            df_idx = pl.read_parquet(CSI1000_PATH)
            day_idx = df_idx.filter(pl.col("trade_date") == td)
            if len(day_idx) == 0:
                issues.append(f"CSI1000 中无 {trade_date} 数据")
            else:
                if "con_codes" in day_idx.columns:
                    cc = day_idx["con_codes"][0]
                    if cc is not None:
                        print(f"  CSI1000 成分股: {len(cc)} 只 ✓")
                    else:
                        issues.append("CSI1000 con_codes 为 null")
                else:
                    issues.append("CSI1000 缺少 con_codes 列")
        else:
            issues.append("CSI1000 parquet 不存在!")

        # 5c. report_rc 基本验证
        print("\n  --- report_rc 验证 ---")
        if REPORT_RC_PATH.exists():
            df_rc = pl.read_parquet(REPORT_RC_PATH)
            missing_rc = [f for f in REPORT_RC_REQUIRED_FIELDS if f not in df_rc.columns]
            if missing_rc:
                issues.append(f"report_rc 缺少字段: {missing_rc}")
            else:
                print("  report_rc 字段完整 ✓")
                day_rc = df_rc.filter(pl.col("report_date").cast(pl.Date) == td)
                if len(day_rc) == 0:
                    warnings.append(f"report_rc 在 {trade_date} 无新增记录")
        else:
            issues.append("report_rc_daily.parquet 不存在!")

        # 5d. ci_l1 新鲜度验证（当前只作为 warning，不阻断）
        print("\n  --- ci_l1 验证 ---")
        if CI_L1_PATH.exists():
            df_ci = pl.read_parquet(CI_L1_PATH)
            missing_ci = [f for f in CI_L1_REQUIRED_FIELDS if f not in df_ci.columns]
            if missing_ci:
                warnings.append(f"ci_l1 缺少字段: {missing_ci}")
            else:
                latest_ci = df_ci["trade_date"].max()
                latest_ci = latest_ci.date() if hasattr(latest_ci, "date") else latest_ci
                warnings.append(f"ci_l1 最新日期为 {latest_ci}，需人工确认是否符合预期")
        else:
            warnings.append("ci_l1_daily.parquet 不存在，研究侧行业映射将退化")

    # 5e. 汇总
    print(f"\n  {'='*40}")
    if issues:
        print(f"  ⚠️  发现 {len(issues)} 个问题:")
        for i, issue in enumerate(issues, 1):
            print(f"    {i}. {issue}")
    else:
        print(f"  ✅ 所有验证通过!")
    if warnings:
        print(f"  [WARN] 额外提示 {len(warnings)} 项:")
        for i, warning in enumerate(warnings, 1):
            print(f"    {i}. {warning}")
    print(f"  {'='*40}")

    return {
        "ok": len(issues) == 0,
        "issues": issues,
        "warnings": warnings,
    }


def run_updater(
    *,
    trade_date: str,
    exec_only: bool,
    validate_only: bool,
    skip_validate: bool,
):
    """Run the updater workflow and return a process-style exit code."""
    print("=" * 60)
    print("  Tushare 每日数据更新器")
    print(f"  目标日期: {trade_date}")
    print(f"  数据目录: {DATA_DIR}")
    print(f"  模式: {'仅执行层' if exec_only else '全量'}")
    print("=" * 60)

    if validate_only:
        validation = validate_update(trade_date, exec_only=exec_only)
        return 0 if validation["ok"] else 1

    print("\n  初始化 Tushare Pro API...")
    pro = init_tushare()

    t0 = time.time()
    stock_result = update_stock_daily(pro, trade_date)
    if not stock_result.get("trading_day", True):
        elapsed = time.time() - t0
        print(f"\n  总耗时: {elapsed:.1f}s")
        print("  非交易日，无需更新。")
        return 0

    ci_result = None
    if not exec_only:
        update_index_daily(pro, trade_date)
        ci_result = update_ci_l1(pro, trade_date)
        update_report_rc(pro, trade_date)

    if not skip_validate:
        validation = validate_update(trade_date, exec_only=exec_only)
        if not validation["ok"]:
            raise ValidationError("; ".join(validation["issues"]))

    elapsed = time.time() - t0
    print(f"\n  总耗时: {elapsed:.1f}s")
    if ci_result and not ci_result.get("updated", False):
        print("  [WARN] ci_l1 未更新，本次任务按当前降级策略继续。")
    print("  Done!")
    return 0


# ==================== Main ====================
def main():
    parser = argparse.ArgumentParser(description="Tushare 每日数据更新器")
    parser.add_argument("--date", type=str, default=None,
                        help="交易日期 (YYYYMMDD), 默认今天")
    parser.add_argument("--exec-only", action="store_true",
                        help="只更新执行层 (stock_daily)")
    parser.add_argument("--validate-only", action="store_true",
                        help="只做验证, 不拉数据")
    parser.add_argument("--skip-validate", action="store_true",
                        help="跳过验证步骤")
    args = parser.parse_args()

    trade_date = args.date or get_today_str()
    try:
        return run_updater(
            trade_date=trade_date,
            exec_only=args.exec_only,
            validate_only=args.validate_only,
            skip_validate=args.skip_validate,
        )
    except ValidationError as e:
        print(f"\n  [FATAL] 数据验证失败: {e}")
        return 1
    except UpdaterError as e:
        print(f"\n  [FATAL] 更新失败: {e}")
        return 1
    except Exception as e:  # pragma: no cover - defensive fallback
        print(f"\n  [FATAL] 未预期异常: {e}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
