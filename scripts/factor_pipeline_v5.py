"""
多因子 LightGBM Pipeline v5 (鲁棒修正 + 因子升级)
==================================================
v4 → v5 改进:

  ── Phase 1: Bug 修复 ──
  1. 收益率: 直接用 pct_chg 累计, 不再依赖前复权 close 比值
  2. label_fwd_return: N日累计复合收益 (避免复权偏差)
  3. TTM 因子 (EP/BP/SP) 加 20 日滞后 (避免财报时滞)
  4. 交易成本: 单边 1.5‰ (买+卖 = 3‰ per turnover)
  5. 训练集前推到 2015 年, 增加样本量

  ── Phase 2: 因子升级 ──
  6. Value PCA: EP + SP + BP → value_score (解决共线性)
  7. 分析师一致预期因子 (report_rc_daily.parquet)
  8. 波动率调整动量 (risk-adjusted momentum)

依赖: polars, lightgbm, numpy, scipy, scikit-learn
"""

import polars as pl
import numpy as np
import lightgbm as lgb
from pathlib import Path
from scipy import stats
from sklearn.decomposition import PCA
import warnings
import json
import time

warnings.filterwarnings("ignore")

# ====================== 配置 ======================
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
STOCK_PATH = DATA_DIR / "stock_daily.parquet"
CSI1000_PATH = DATA_DIR / "index_daily" / "000852.SH.parquet"
INDUSTRY_PATH = DATA_DIR / "ci_l1_daily.parquet"
REPORT_PATH = DATA_DIR / "report_rc_daily.parquet"
OUTPUT_DIR = ROOT_DIR / "research_lab" / "ml_output_v5"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

WIN_5, WIN_10, WIN_20, WIN_60 = 5, 10, 20, 60
ANALYST_WIN = 63  # 约 3 个月交易日
FORWARD_DAYS = 20
TTM_LAG = 20  # 财报滞后天数

# 延长训练集
TRAIN_START, TRAIN_END = "2015-01-01", "2024-06-30"
VALID_START, VALID_END = "2024-07-01", "2025-06-30"
TEST_START, TEST_END = "2025-07-01", "2026-03-31"

TOP_N = 30
IC_THRESHOLD = 0.01
COST_BPS = 15  # 单边交易成本 (万分之15 = 1.5‰)
# =============================================


# ──────────────────────── 1. 构建中证1000成分股映射 ────────────────────────
def build_universe(csi_path: Path) -> pl.DataFrame:
    print("  [universe] loading CSI1000 constituents...")
    idx = pl.read_parquet(csi_path)
    idx = idx.filter(pl.col("con_codes").is_not_null())
    idx = idx.with_columns(pl.col("trade_date").cast(pl.Date).alias("date"))
    universe = idx.select(["date", "con_codes"]).explode("con_codes")
    universe = universe.rename({"con_codes": "ts_code"})
    print(
        f"  [universe] {universe['date'].n_unique()} dates, "
        f"{universe['ts_code'].n_unique()} unique stocks"
    )
    return universe


# ──────────────────────── 2. 构建中信一级行业映射 ────────────────────────
def build_industry_map(ind_path: Path) -> pl.DataFrame:
    print("  [industry] loading CITIC L1 industry mapping...")
    ind = pl.read_parquet(ind_path, columns=["trade_date", "l1_name", "con_codes"])
    ind = ind.filter(pl.col("con_codes").is_not_null())
    ind = ind.with_columns(pl.col("trade_date").cast(pl.Date).alias("date"))
    ind_map = ind.select(["date", "l1_name", "con_codes"]).explode("con_codes")
    ind_map = ind_map.rename({"con_codes": "ts_code", "l1_name": "industry"})
    print(
        f"  [industry] {ind_map['industry'].n_unique()} industries, "
        f"{len(ind_map):,} records"
    )
    return ind_map


# ──────────────────────── 3. 构建分析师一致预期因子 ────────────────────────
def build_analyst_factors(report_path: Path) -> pl.DataFrame:
    """
    从卖方盈利预测数据中提取每只股票每个报告日的日级聚合。
    后续在全量股票日频表上做 trailing 63 日滚动，
    避免按 month 回填造成的前视偏差。
    """
    print("  [analyst] loading report_rc_daily.parquet...")
    t0 = time.time()
    df = pl.read_parquet(
        report_path, columns=["report_date", "ts_code", "eps", "rating"]
    )
    df = df.with_columns(pl.col("report_date").cast(pl.Date).alias("date"))
    df = df.filter(pl.col("ts_code").is_not_null())

    # 评级映射
    rating_map = {
        "买入": 5.0,
        "强烈推荐": 5.0,
        "推荐": 5.0,
        "增持": 4.0,
        "谨慎推荐": 4.0,
        "优于大市": 4.0,
        "跑赢行业": 4.0,
        "中性": 3.0,
        "持有": 3.0,
        "同步大市": 3.0,
        "减持": 2.0,
        "回避": 2.0,
        "弱于大市": 2.0,
        "卖出": 1.0,
    }

    df = df.with_columns(
        pl.col("rating")
        .replace_strict(rating_map, default=None)
        .cast(pl.Float64)
        .alias("rating_num")
    )

    daily = df.group_by(["ts_code", "date"]).agg(
        [
            pl.len().cast(pl.Float64).alias("_report_count_day"),
            pl.col("eps")
            .drop_nulls()
            .median()
            .cast(pl.Float64)
            .alias("_consensus_eps_day"),
            pl.col("rating_num")
            .drop_nulls()
            .mean()
            .cast(pl.Float64)
            .alias("_avg_rating_day"),
        ]
    )
    daily = daily.sort(["ts_code", "date"])

    print(f"  [analyst] {len(daily):,} stock-days in {time.time() - t0:.1f}s")
    return daily


# ──────────────────────── 4. 加载股票数据 ────────────────────────
def load_stock_data() -> pl.DataFrame:
    """
    加载全A日频数据.
    v5 改进: 仍做前复权(用于价格类因子), 但收益率直接用 pct_chg.
    """
    print("  [load] reading stock_daily.parquet...")
    t0 = time.time()
    df = pl.read_parquet(STOCK_PATH)
    print(f"  [load] {len(df):,} rows loaded in {time.time() - t0:.1f}s")

    df = df.with_columns(pl.col("trade_date").cast(pl.Date).alias("date"))

    # 过滤停牌 + ST
    before = len(df)
    df = df.filter((pl.col("vol") > 0) & (pl.col("is_st") == 0))
    print(f"  [load] {len(df):,} rows after removing {before - len(df):,} halted/ST")

    # 前复权 (用于价格类因子, 如 momentum/ma_bias)
    # 注意: 这里仍用 last adj_factor, 但 label/return 不依赖它
    df = df.sort(["ts_code", "date"])
    df = df.with_columns(
        pl.col("adj_factor").last().over("ts_code").alias("_latest_adj")
    )
    df = df.with_columns(
        (pl.col("adj_factor") / pl.col("_latest_adj")).alias("_adj_mult")
    )
    for col in ["open", "high", "low", "close"]:
        df = df.with_columns((pl.col(col) * pl.col("_adj_mult")).alias(f"adj_{col}"))
    df = df.drop(["_latest_adj", "_adj_mult"])

    # 日收益率: 直接用 pct_chg (已考虑除权, 百分比→小数)
    df = df.with_columns((pl.col("pct_chg") / 100.0).alias("daily_return"))

    # 保留 month 字段, 便于下游报表/调试
    df = df.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("month"))

    print(
        f"  [load] {df['date'].min()} -> {df['date'].max()}, "
        f"{df['ts_code'].n_unique()} stocks"
    )
    return df


# ──────────────────────── 5. 组装 ────────────────────────
def assemble_data(
    df: pl.DataFrame, universe: pl.DataFrame, ind_map: pl.DataFrame
) -> pl.DataFrame:
    print("  [assemble] joining universe + industry...")
    before = df["ts_code"].n_unique()

    # 限制选股池
    df = df.join(universe, on=["date", "ts_code"], how="inner")
    print(f"  [assemble] {before} -> {df['ts_code'].n_unique()} stocks (CSI1000)")

    # 行业
    df = df.join(
        ind_map.select(["date", "ts_code", "industry"]),
        on=["date", "ts_code"],
        how="left",
    )
    df = df.with_columns(pl.col("industry").fill_null("Unknown"))

    print(f"  [assemble] {df['industry'].n_unique()} industries, {len(df):,} rows")
    return df


# ──────────────────────── 5b. 分析师因子滚动窗口 ────────────────────────
def add_analyst_features(
    df: pl.DataFrame, sym: str = "ts_code", window_size: int = ANALYST_WIN
) -> pl.DataFrame:
    required_defaults = {
        "_report_count_day": pl.lit(0.0, dtype=pl.Float64),
        "_consensus_eps_day": pl.lit(None, dtype=pl.Float64),
        "_avg_rating_day": pl.lit(None, dtype=pl.Float64),
    }
    missing = [name for name in required_defaults if name not in df.columns]
    if missing:
        df = df.with_columns(*(required_defaults[name].alias(name) for name in missing))

    df = df.with_columns(
        pl.col("_report_count_day")
        .fill_null(0.0)
        .cast(pl.Float64)
        .alias("_report_count_day"),
        pl.col("_consensus_eps_day").cast(pl.Float64),
        pl.col("_avg_rating_day").cast(pl.Float64),
    )
    df = df.with_columns(
        pl.col("_report_count_day")
        .rolling_sum(window_size=window_size, min_samples=1)
        .over(sym)
        .alias("analyst_coverage_3m"),
        pl.col("_consensus_eps_day")
        .rolling_mean(window_size=window_size, min_samples=1)
        .over(sym)
        .alias("consensus_eps_3m"),
        pl.col("_avg_rating_day")
        .rolling_mean(window_size=window_size, min_samples=1)
        .over(sym)
        .alias("avg_rating_3m"),
    )
    return df.with_columns(
        pl.col("analyst_coverage_3m").fill_null(0.0),
        pl.col("consensus_eps_3m").fill_null(0.0),
        pl.col("avg_rating_3m").fill_null(0.0),
    ).drop(["_report_count_day", "_consensus_eps_day", "_avg_rating_day"])


# ──────────────────────── 6. 因子计算 ────────────────────────
def compute_factors(df: pl.DataFrame) -> pl.DataFrame:
    """
    30 个因子:
    - 20 个技术因子 (用前复权价格 adj_close)
    - 7 个基本面/规模因子 (TTM加滞后)
    - 3 个分析师因子
    """
    t0 = time.time()
    print("  [factors] computing 30 factors...")
    sym = "ts_code"

    # volume 变化率
    df = df.with_columns(
        (pl.col("vol") / pl.col("vol").shift(1).over(sym) - 1).alias("_vol_ret"),
    )

    # ===== 技术因子 (20个, 用 adj_close / adj_open / adj_high / adj_low) =====

    # 动量 (用前复权价格)
    df = df.with_columns(
        (pl.col("adj_close") / pl.col("adj_close").shift(WIN_20).over(sym) - 1).alias(
            "momentum_20"
        ),
        (pl.col("adj_close") / pl.col("adj_close").shift(WIN_5).over(sym) - 1).alias(
            "momentum_5"
        ),
        (pl.col("adj_close") / pl.col("adj_close").shift(WIN_60).over(sym) - 1).alias(
            "momentum_60"
        ),
    )

    # 波动率 + 成交量均值
    df = df.with_columns(
        pl.col("daily_return")
        .rolling_std(window_size=WIN_20)
        .over(sym)
        .alias("volatility_20"),
        pl.col("vol").rolling_mean(window_size=WIN_20).over(sym).alias("turnover_mean"),
    )

    # 量价背离
    df = df.with_columns(
        (
            -pl.rolling_corr("daily_return", "_vol_ret", window_size=WIN_20).over(sym)
        ).alias("vol_price_div"),
    )

    # 振幅
    df = df.with_columns(
        ((pl.col("adj_high") - pl.col("adj_low")) / pl.col("adj_close"))
        .rolling_mean(window_size=WIN_20)
        .over(sym)
        .alias("amplitude_20"),
    )

    # 均线偏离
    df = df.with_columns(
        (
            pl.col("adj_close")
            / pl.col("adj_close").rolling_mean(window_size=WIN_20).over(sym)
            - 1
        ).alias("close_ma_bias"),
    )

    # 成交量变化
    df = df.with_columns(
        (
            pl.col("vol") / pl.col("vol").rolling_mean(window_size=WIN_20).over(sym) - 1
        ).alias("volume_change"),
    )

    # 上影线
    df = df.with_columns(
        (
            (pl.col("adj_high") - pl.max_horizontal("adj_open", "adj_close"))
            / (pl.col("adj_high") - pl.col("adj_low")).clip(lower_bound=1e-8)
        ).alias("upper_shadow"),
    )

    # 偏度
    df = df.with_columns(
        pl.col("daily_return").rolling_mean(window_size=WIN_20).over(sym).alias("_rm"),
        pl.col("daily_return").rolling_std(window_size=WIN_20).over(sym).alias("_rs"),
    )
    df = df.with_columns(
        (
            (pl.col("daily_return") - pl.col("_rm"))
            / pl.col("_rs").clip(lower_bound=1e-8)
        )
        .pow(3)
        .rolling_mean(window_size=WIN_20)
        .over(sym)
        .alias("return_skew"),
    )
    df = df.drop(["_rm", "_rs"])

    # RSI
    df = df.with_columns(
        pl.col("daily_return")
        .clip(lower_bound=0)
        .rolling_mean(window_size=14)
        .over(sym)
        .alias("_ag"),
        (-pl.col("daily_return").clip(upper_bound=0))
        .rolling_mean(window_size=14)
        .over(sym)
        .alias("_al"),
    )
    df = df.with_columns(
        (100 - 100 / (1 + pl.col("_ag") / pl.col("_al").clip(lower_bound=1e-8))).alias(
            "rsi_14"
        ),
    )
    df = df.drop(["_ag", "_al"])

    # ATR
    df = df.with_columns(pl.col("adj_close").shift(1).over(sym).alias("_pc"))
    df = df.with_columns(
        pl.max_horizontal(
            pl.col("adj_high") - pl.col("adj_low"),
            (pl.col("adj_high") - pl.col("_pc")).abs(),
            (pl.col("adj_low") - pl.col("_pc")).abs(),
        ).alias("_tr"),
    )
    df = df.with_columns(
        (
            pl.col("_tr").rolling_mean(window_size=WIN_20).over(sym)
            / pl.col("adj_close")
        ).alias("atr_20"),
    )
    df = df.drop(["_pc", "_tr"])

    # Amihud (|ret| / amount_千元)
    df = df.with_columns(
        (pl.col("daily_return").abs() / pl.col("amount").clip(lower_bound=1.0) * 1e6)
        .rolling_mean(window_size=WIN_20)
        .over(sym)
        .alias("amihud_20"),
    )

    # 下行波动率
    df = df.with_columns(
        pl.col("daily_return")
        .clip(upper_bound=0)
        .pow(2)
        .rolling_mean(window_size=WIN_20)
        .over(sym)
        .sqrt()
        .alias("downside_vol"),
    )

    # 跳空
    df = df.with_columns(
        (pl.col("adj_open") / pl.col("adj_close").shift(1).over(sym) - 1).alias(
            "gap_ratio"
        ),
    )

    # 价格加速度
    df = df.with_columns(
        (pl.col("momentum_5") - pl.col("momentum_5").shift(WIN_5).over(sym)).alias(
            "price_accel"
        ),
    )

    # 短长期量比
    df = df.with_columns(
        (
            pl.col("vol").rolling_mean(window_size=WIN_5).over(sym)
            / pl.col("vol")
            .rolling_mean(window_size=WIN_20)
            .over(sym)
            .clip(lower_bound=1.0)
        ).alias("vol_ratio_5_20"),
    )

    # 下影线
    df = df.with_columns(
        (
            (pl.min_horizontal("adj_open", "adj_close") - pl.col("adj_low"))
            / (pl.col("adj_high") - pl.col("adj_low")).clip(lower_bound=1e-8)
        ).alias("lower_shadow"),
    )

    # ===== Phase 2 新增: 波动率调整动量 =====
    df = df.with_columns(
        (pl.col("momentum_20") / pl.col("volatility_20").clip(lower_bound=1e-8)).alias(
            "risk_adj_mom_20"
        ),
    )

    # ===== 分析师因子 (全量日频上 trailing 63 日) =====
    df = add_analyst_features(df, sym=sym)

    # ===== 基本面/规模因子 (7个, TTM 加滞后) =====

    # F1. EP = 1/PE_TTM (滞后 TTM_LAG 天)
    df = df.with_columns(
        pl.when(pl.col("pe_ttm").shift(TTM_LAG).over(sym) > 0)
        .then(1.0 / pl.col("pe_ttm").shift(TTM_LAG).over(sym))
        .otherwise(0.0)
        .alias("ep_ttm"),
    )

    # F2. BP = 1/PB (滞后)
    df = df.with_columns(
        pl.when(pl.col("pb").shift(TTM_LAG).over(sym) > 0)
        .then(1.0 / pl.col("pb").shift(TTM_LAG).over(sym))
        .otherwise(0.0)
        .alias("bp"),
    )

    # F3. SP = 1/PS_TTM (滞后)
    df = df.with_columns(
        pl.when(pl.col("ps_ttm").shift(TTM_LAG).over(sym) > 0)
        .then(1.0 / pl.col("ps_ttm").shift(TTM_LAG).over(sym))
        .otherwise(0.0)
        .alias("sp_ttm"),
    )

    # F4. 换手率 20日均值
    df = df.with_columns(
        pl.col("turnover_rate_f")
        .rolling_mean(window_size=WIN_20)
        .over(sym)
        .alias("turn_rate_ma20"),
    )

    # F5. PE 变化率 (滞后)
    df = df.with_columns(
        pl.when(pl.col("pe_ttm").shift(WIN_20 + TTM_LAG).over(sym) > 0)
        .then(
            pl.col("pe_ttm").shift(TTM_LAG).over(sym)
            / pl.col("pe_ttm").shift(WIN_20 + TTM_LAG).over(sym)
            - 1
        )
        .otherwise(0.0)
        .alias("pe_change_20"),
    )

    # F6. 换手率变化
    df = df.with_columns(
        (
            pl.col("turnover_rate_f")
            / pl.col("turnover_rate_f")
            .rolling_mean(window_size=WIN_20)
            .over(sym)
            .clip(lower_bound=0.01)
            - 1
        ).alias("turn_rate_change"),
    )

    # F7. 市值因子: ln(total_mv)
    df = df.with_columns(
        pl.col("total_mv").log().alias("ln_total_mv"),
    )

    df = df.drop(["_vol_ret"])
    elapsed = time.time() - t0
    print(f"  [factors] 30 factors in {elapsed:.1f}s")
    return df


TECH_FACTORS = [
    "momentum_20",
    "momentum_5",
    "momentum_60",
    "volatility_20",
    "turnover_mean",
    "vol_price_div",
    "amplitude_20",
    "close_ma_bias",
    "volume_change",
    "upper_shadow",
    "return_skew",
    "rsi_14",
    "atr_20",
    "amihud_20",
    "downside_vol",
    "gap_ratio",
    "price_accel",
    "vol_ratio_5_20",
    "lower_shadow",
    "risk_adj_mom_20",  # Phase 2 新增
]

FUND_FACTORS = [
    "ep_ttm",
    "bp",
    "sp_ttm",
    "turn_rate_ma20",
    "pe_change_20",
    "turn_rate_change",
    "ln_total_mv",
]

ANALYST_FACTORS = [
    "analyst_coverage_3m",
    "consensus_eps_3m",
    "avg_rating_3m",
]

ALL_FACTORS = TECH_FACTORS + FUND_FACTORS + ANALYST_FACTORS


# ──────────────────────── Phase 2: Value PCA ────────────────────────
def add_value_pca(df: pl.DataFrame) -> pl.DataFrame:
    """
    对 EP + SP + BP 做 PCA, 取第一主成分作为 value_score.
    替代三个原始因子, 解决共线性.
    """
    print("  [PCA] computing value_score from EP+SP+BP...")
    value_cols = ["ep_ttm", "bp", "sp_ttm"]

    # 按日期做截面 PCA: 取全局 PCA (简化)
    valid_mask = df.select(value_cols).drop_nulls().height
    vals = df.select(value_cols).fill_null(0.0).to_numpy().astype(np.float32)

    # 标准化
    mean = np.nanmean(vals, axis=0)
    std = np.nanstd(vals, axis=0) + 1e-8
    vals_z = (vals - mean) / std

    pca = PCA(n_components=1)
    score = pca.fit_transform(vals_z).flatten()
    print(f"  [PCA] explained variance: {pca.explained_variance_ratio_[0]:.1%}")

    df = df.with_columns(pl.Series("value_score", score))
    return df


# ──────────────────────── Rank 标准化 ────────────────────────
def cross_sectional_rank(df: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    print(f"  [rank] {len(cols)} factors...")
    for col in cols:
        df = df.with_columns(
            (
                pl.col(col).rank(method="average").over("date")
                / pl.col(col).count().over("date")
            ).alias(f"{col}_rank")
        )
    return df


# ──────────────────────── 标签: 前向收益 (全量数据) ────────────────────────
def compute_forward_returns(
    df: pl.DataFrame, horizons: tuple[int, ...] = (WIN_10, FORWARD_DAYS)
) -> pl.DataFrame:
    """
    用 pct_chg 累计复合收益做前向标签.
    必须在全量股票日频表上计算, 避免 universe filter 造成时序断裂。
    """
    print("  [label] computing forward returns from pct_chg on ALL stocks...")
    sym = "ts_code"

    # 累计复合收益: 先计算 ln(1+r) 的滚动和, 再 exp
    df = df.with_columns((1 + pl.col("daily_return")).log().alias("_log_ret"))

    # 向前 FORWARD_DAYS 天的累计收益 = shift(-FORWARD_DAYS) 的累计 - 当前累计
    df = df.with_columns(pl.col("_log_ret").cum_sum().over(sym).alias("_cum_log_ret"))

    unique_horizons = sorted(set(horizons))
    for horizon in unique_horizons:
        col = (
            "label_fwd_return"
            if horizon == FORWARD_DAYS
            else f"label_fwd_return_{horizon}"
        )
        df = df.with_columns(
            (
                (
                    pl.col("_cum_log_ret").shift(-horizon).over(sym)
                    - pl.col("_cum_log_ret")
                ).exp()
                - 1
            ).alias(col)
        )

    df = df.drop(["_log_ret", "_cum_log_ret"])

    if "label_fwd_return" in df.columns:
        valid_col = "label_fwd_return"
    else:
        primary_horizon = unique_horizons[0]
        valid_col = f"label_fwd_return_{primary_horizon}"

    valid = df.filter(pl.col(valid_col).is_not_null())
    print(f"  [label] {len(valid):,}/{len(df):,} valid for {valid_col}")
    return df


# ──────────────────────── 标签: 行业中性化 ────────────────────────
def generate_labels(df: pl.DataFrame) -> pl.DataFrame:
    """
    在 CSI1000 截面内对已经预先算好的 20 日前向收益做行业中性化。
    """
    print("  [label] neutralizing 20d forward returns within CSI1000 industries...")
    df = df.with_columns(
        (
            pl.col("label_fwd_return")
            - pl.col("label_fwd_return").mean().over(["date", "industry"])
        ).alias("label_neutral"),
    )
    valid = df.filter(pl.col("label_neutral").is_not_null())
    print(f"  [label] {len(valid):,}/{len(df):,} neutralized")
    return df


# ──────────────────────── IC 筛选 ────────────────────────
def compute_rank_ic(
    df: pl.DataFrame, factor_cols: list[str], label_col: str = "label_neutral"
) -> dict:
    print(f"  [IC] {len(factor_cols)} factors...")
    valid = df.filter(pl.col(label_col).is_not_null())
    for col in factor_cols:
        valid = valid.filter(pl.col(col).is_not_null())

    dates = sorted(valid["date"].unique().to_list())
    ic_results = {col: [] for col in factor_cols}

    for d in dates:
        day_df = valid.filter(pl.col("date") == d)
        if len(day_df) < 30:
            continue
        label_arr = day_df[label_col].to_numpy()
        for col in factor_cols:
            corr, _ = stats.spearmanr(day_df[col].to_numpy(), label_arr)
            if not np.isnan(corr):
                ic_results[col].append(corr)

    summary = {}
    for col in factor_cols:
        ics = np.array(ic_results[col])
        if len(ics) == 0:
            summary[col] = {"mean_ic": 0.0, "ic_ir": 0.0, "pct_pos": 0.0}
            continue
        summary[col] = {
            "mean_ic": round(float(ics.mean()), 4),
            "ic_ir": round(float(ics.mean() / (ics.std() + 1e-8)), 4),
            "pct_pos": round(float((ics > 0).mean()), 4),
        }

    print(f"\n  {'Factor':<30s} {'IC':>7s} {'IC_IR':>7s} {'%Pos':>6s}")
    print("  " + "-" * 54)
    for col, v in sorted(summary.items(), key=lambda x: -abs(x[1]["mean_ic"])):
        tag = "  " if abs(v["mean_ic"]) >= IC_THRESHOLD else "xx"
        print(
            f"  {tag} {col:<28s} {v['mean_ic']:>+7.4f} {v['ic_ir']:>7.3f} {v['pct_pos']:>5.1%}"
        )

    return summary


def filter_by_ic(ic_summary: dict) -> list[str]:
    kept = [c for c, v in ic_summary.items() if abs(v["mean_ic"]) >= IC_THRESHOLD]
    print(f"\n  [IC] kept {len(kept)}/{len(ic_summary)}")
    return kept


# ──────────────────────── 切分 ────────────────────────
def split(df):
    def _f(d, s, e):
        return d.filter(
            (pl.col("date") >= pl.lit(s).str.to_date("%Y-%m-%d"))
            & (pl.col("date") <= pl.lit(e).str.to_date("%Y-%m-%d"))
        )

    tr = _f(df, TRAIN_START, TRAIN_END)
    va = _f(df, VALID_START, VALID_END)
    te = _f(df, TEST_START, TEST_END)
    for n, d in [("train", tr), ("valid", va), ("test", te)]:
        print(
            f"  [split] {n:5s}: {len(d):>8,} rows, "
            f"{d['date'].min()} -> {d['date'].max()}"
        )
    return tr, va, te


def prepare(df, feat_cols, label="label_neutral"):
    d = df.filter(pl.col(label).is_not_null())
    for c in feat_cols:
        d = d.filter(pl.col(c).is_not_null())
    X = d.select(feat_cols).to_numpy().astype(np.float32)
    y = d[label].to_numpy().astype(np.float32)
    g = d.group_by("date", maintain_order=True).len()["len"].to_numpy()
    return X, y, g, d


# ──────────────────────── 训练 ────────────────────────
def train_model(Xt, yt, gt, Xv, yv, gv, feat_names):
    print(f"\n  [train] X_train={Xt.shape}, X_valid={Xv.shape}")

    # Regression
    print("  --- Huber Regression ---")
    ds_t = lgb.Dataset(Xt, label=yt, feature_name=feat_names)
    ds_v = lgb.Dataset(Xv, label=yv, feature_name=feat_names, reference=ds_t)
    p_reg = {
        "objective": "huber",
        "metric": "mae",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_child_samples": 30,
        "feature_fraction": 0.75,
        "bagging_fraction": 0.75,
        "bagging_freq": 3,
        "lambda_l1": 0.01,
        "lambda_l2": 0.1,
        "max_depth": 7,
        "verbose": -1,
        "seed": 42,
    }
    m_reg = lgb.train(
        p_reg,
        ds_t,
        num_boost_round=2000,
        valid_sets=[ds_t, ds_v],
        valid_names=["train", "valid"],
        callbacks=[
            lgb.log_evaluation(200),
            lgb.early_stopping(100, first_metric_only=True),
        ],
    )

    # LambdaRank
    print("  --- LambdaRank ---")

    def disc(y, groups):
        out = np.zeros_like(y, dtype=np.int32)
        i = 0
        for g in groups:
            r = stats.rankdata(y[i : i + g], method="average") / g * 5
            out[i : i + g] = np.clip(r.astype(np.int32), 0, 4)
            i += g
        return out

    ds_tr = lgb.Dataset(Xt, label=disc(yt, gt), group=gt, feature_name=feat_names)
    ds_vr = lgb.Dataset(
        Xv, label=disc(yv, gv), group=gv, feature_name=feat_names, reference=ds_tr
    )
    p_rank = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "eval_at": [5, 20],
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_child_samples": 30,
        "feature_fraction": 0.75,
        "bagging_fraction": 0.75,
        "bagging_freq": 3,
        "lambda_l1": 0.01,
        "lambda_l2": 0.1,
        "max_depth": 7,
        "verbose": -1,
        "seed": 42,
    }
    m_rank = lgb.train(
        p_rank,
        ds_tr,
        num_boost_round=2000,
        valid_sets=[ds_tr, ds_vr],
        valid_names=["train", "valid"],
        callbacks=[
            lgb.log_evaluation(200),
            lgb.early_stopping(100, first_metric_only=True),
        ],
    )

    def eval_ic(pred, y_true, groups):
        ics, i = [], 0
        for g in groups:
            if g >= 20:
                c, _ = stats.spearmanr(pred[i : i + g], y_true[i : i + g])
                if not np.isnan(c):
                    ics.append(c)
            i += g
        return np.mean(ics) if ics else 0.0

    ic_r = eval_ic(m_reg.predict(Xv), yv, gv)
    ic_l = eval_ic(m_rank.predict(Xv), yv, gv)
    print(f"\n  Validation Rank IC:  Regression={ic_r:+.4f}  LambdaRank={ic_l:+.4f}")

    best = (m_reg, "Regression") if ic_r >= ic_l else (m_rank, "LambdaRank")
    print(f"  ** Selected: {best[1]} **")
    best[0].save_model(str(OUTPUT_DIR / "lgbm_best_v5.txt"))

    imp = best[0].feature_importance(importance_type="gain")
    print(f"\n  Top features:")
    for n, i in sorted(zip(feat_names, imp), key=lambda x: -x[1])[:15]:
        bar = "#" * int(i / max(imp) * 30)
        print(f"    {n:<30s} {i:>8.0f} {bar}")

    return best


# ──────────────────────── 回测 (v5: 加交易成本) ────────────────────────
def get_backtest_return_config(freq: str) -> tuple[str, int]:
    if freq == "biweekly":
        return "label_fwd_return_10", WIN_10
    if freq == "monthly":
        return "label_fwd_return", FORWARD_DAYS
    raise ValueError(f"Unsupported backtest frequency: {freq}")


def backtest(test_df, model, feat_cols, top_n=30, freq="monthly"):
    return_col, holding_days = get_backtest_return_config(freq)
    print(
        f"\n  [bt] top-{top_n}, {freq}, horizon={holding_days}d, cost={COST_BPS}bps/side"
    )
    tc = test_df.filter(pl.col(return_col).is_not_null())
    for c in feat_cols:
        tc = tc.filter(pl.col(c).is_not_null())
    if len(tc) == 0:
        print("  No data!")
        return None

    scores = model.predict(tc.select(feat_cols).to_numpy().astype(np.float32))
    tc = tc.with_columns(pl.Series("score", scores))

    dates = sorted(tc["date"].unique().to_list())
    if freq == "biweekly":
        rb_dates = [dates[i] for i in range(0, len(dates), 10)]
    else:
        tc2 = tc.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("m"))
        rb_dates = (
            tc2.group_by("m")
            .agg(pl.col("date").min().alias("d"))
            .sort("m")["d"]
            .to_list()
        )

    results = []
    prev_holdings = set()

    for d in rb_dates:
        day = tc.filter(pl.col("date") == d)
        if len(day) < top_n:
            continue
        top = day.sort("score", descending=True).head(top_n)
        bot = day.sort("score", descending=True).tail(top_n)

        cur_holdings = set(top["ts_code"].to_list())

        # 交易成本: 只对换手部分收费
        if prev_holdings:
            turnover = len(cur_holdings - prev_holdings) / top_n  # 换手比例
        else:
            turnover = 1.0  # 首期全买入
        cost = turnover * COST_BPS * 2 / 10000  # 买+卖两边

        pr = float(top[return_col].mean()) - cost
        br = float(day[return_col].mean())
        ls = float(top[return_col].mean() - bot[return_col].mean())

        results.append(
            {
                "date": str(d),
                "port": pr,
                "bench": br,
                "excess": pr - br,
                "ls": ls,
                "turnover": round(turnover, 2),
                "cost": round(cost * 100, 2),  # 百分比
                "top5": top["ts_code"].head(5).to_list(),
            }
        )
        prev_holdings = cur_holdings

    if not results:
        return None

    pr = np.array([r["port"] for r in results])
    br = np.array([r["bench"] for r in results])
    ex = np.array([r["excess"] for r in results])
    ls = np.array([r["ls"] for r in results])

    cum_p = np.prod(1 + pr) - 1
    cum_b = np.prod(1 + br) - 1
    cum_ls = np.prod(1 + ls) - 1
    wr = (ex > 0).mean()
    nav = np.cumprod(1 + pr)
    mdd = (1 - nav / np.maximum.accumulate(nav)).max()
    ann_r = (1 + cum_p) ** (252 / max(len(pr) * holding_days, 1)) - 1
    ann_v = pr.std() * np.sqrt(252 / holding_days)
    sharpe = ann_r / (ann_v + 1e-8)
    ir = ex.mean() / (ex.std() + 1e-8) * np.sqrt(252 / holding_days)
    avg_cost = np.mean([r["cost"] for r in results])
    avg_turnover = np.mean([r["turnover"] for r in results])

    print(f"\n  {'=' * 65}")
    print(
        f"  {freq.upper()} TOP-{top_n} RESULTS  (CSI1000, horizon={holding_days}d, cost={COST_BPS}bps)"
    )
    print(f"  {'=' * 65}")
    print(f"  Portfolio:  {cum_p:>+8.2%}   Benchmark: {cum_b:>+8.2%}")
    print(f"  Excess:     {cum_p - cum_b:>+8.2%}   Long-Short: {cum_ls:>+8.2%}")
    print(f"  Win rate:   {wr:>8.1%}   Max DD:     {mdd:>8.2%}")
    print(f"  Sharpe:     {sharpe:>8.2f}   Info Ratio: {ir:>8.2f}")
    print(f"  Ann. Ret:   {ann_r:>8.2%}   Ann. Vol:   {ann_v:>8.2%}")
    print(f"  Avg Turn:   {avg_turnover:>8.1%}   Avg Cost:   {avg_cost:>7.2f}%")
    print(f"  {'=' * 65}")

    print(f"\n  Date          Port     Bench    Excess   L/S      Turn  Cost")
    print(f"  {'-' * 70}")
    for r in results:
        f = "+" if r["excess"] > 0 else " "
        print(
            f"  {r['date']}  {r['port']:>+6.2%}  {r['bench']:>+6.2%}  "
            f"{f}{r['excess']:>+5.2%}  {r['ls']:>+6.2%}  "
            f"{r['turnover']:>4.0%}  {r['cost']:>5.2f}%"
        )

    out = {
        "config": {
            "freq": freq,
            "top_n": top_n,
            "n_factors": len(feat_cols),
            "universe": "CSI1000",
            "industry": "CITIC_L1",
            "cost_bps": COST_BPS,
            "ttm_lag": TTM_LAG,
            "holding_days": holding_days,
            "return_col": return_col,
        },
        "summary": {
            "cum_port": round(cum_p, 4),
            "cum_bench": round(cum_b, 4),
            "excess": round(cum_p - cum_b, 4),
            "long_short": round(cum_ls, 4),
            "win_rate": round(float(wr), 4),
            "sharpe": round(float(sharpe), 4),
            "max_dd": round(float(mdd), 4),
            "ir": round(float(ir), 4),
            "ann_return": round(float(ann_r), 4),
            "ann_vol": round(float(ann_v), 4),
            "avg_turnover": round(float(avg_turnover), 4),
            "avg_cost_pct": round(float(avg_cost), 4),
        },
        "periods": results,
    }
    with open(OUTPUT_DIR / f"bt_{freq}.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    return out


# ──────────────────────── Main ────────────────────────
def main():
    t0 = time.time()
    print("=" * 68)
    print("  Factor Pipeline v5.2 (Analyst as-of + full-series labels)")
    print("  Phase 1: pct_chg returns, TTM lag, tx costs, extended train")
    print("  Phase 2: Value PCA, analyst factors, risk-adj momentum")
    print("  FIX: analyst factors + forward labels computed on ALL stocks first")
    print("=" * 68)

    # 1-2. Universe & Industry
    print("\n[1/9] Build CSI1000 universe")
    universe = build_universe(CSI1000_PATH)

    print("\n[2/9] Build CITIC L1 industry map")
    ind_map = build_industry_map(INDUSTRY_PATH)

    # 3. Analyst factors
    print("\n[3/9] Build analyst report-day aggregates")
    analyst = build_analyst_factors(REPORT_PATH)

    # 4. Load data
    print("\n[4/9] Load stock data (pct_chg based returns)")
    df = load_stock_data()

    print("\n[4b/9] Attach analyst report-day aggregates")
    df = df.join(analyst, on=["ts_code", "date"], how="left")

    # 5. Factors — 在全量数据上计算, 保证 shift()/rolling 连续性
    print("\n[5/9] Compute 30 factors (on ALL stocks for continuity)")
    df = compute_factors(df)

    # 5b. Value PCA
    print("\n[5b/9] Value PCA (EP+SP+BP → value_score)")
    df = add_value_pca(df)

    # 5c. Labels — 在全量数据上先算前向收益, 再过滤 universe
    print("\n[5c/9] Forward returns on ALL stocks")
    df = compute_forward_returns(df)

    # 6. Assemble — 此时才过滤到中证1000 + 合并行业
    print("\n[6/9] Assemble (universe + industry)")
    df = assemble_data(df, universe, ind_map)

    # Update factor list with value_score
    all_factors_with_pca = [
        f for f in ALL_FACTORS if f not in ("ep_ttm", "bp", "sp_ttm")
    ]
    all_factors_with_pca.append("value_score")

    # 7. Rank — 在 CSI1000 截面内做 rank
    print("\n[7/9] Cross-sectional rank (within CSI1000)")
    df = cross_sectional_rank(df, all_factors_with_pca)

    # 8. Labels
    print("\n[8/9] Industry-neutral labels (within CSI1000)")
    df = generate_labels(df)

    # Save
    factor_path = OUTPUT_DIR / "factor_table_v5.parquet"
    print(f"  [save] writing {factor_path}...")
    df.write_parquet(factor_path)

    # 9. IC + Train + Backtest
    print("\n[9/9] IC screening + Train + Backtest")
    rank_cols = [f"{c}_rank" for c in all_factors_with_pca]
    ic_df = df.filter(pl.col("date") <= pl.lit(VALID_END).str.to_date("%Y-%m-%d"))
    ic_summary = compute_rank_ic(ic_df, rank_cols, "label_neutral")
    kept = filter_by_ic(ic_summary)

    with open(OUTPUT_DIR / "ic_v5.json", "w") as f:
        json.dump(ic_summary, f, indent=2)

    print("\n  --- Split & Train ---")
    tr, va, te = split(df)
    Xt, yt, gt, _ = prepare(tr, kept)
    Xv, yv, gv, _ = prepare(va, kept)
    model, model_name = train_model(Xt, yt, gt, Xv, yv, gv, kept)

    print("\n  --- Backtest ---")
    backtest(te, model, kept, TOP_N, "monthly")
    print()
    backtest(te, model, kept, TOP_N, "biweekly")

    elapsed = time.time() - t0
    print(f"\n{'=' * 68}")
    print(f"  v5.2 done! {elapsed:.0f}s, model={model_name}")
    print(f"  output: {OUTPUT_DIR}")
    print(f"  factors: {len(kept)} (w/ PCA value_score + analyst + risk_adj_mom)")
    print(f"  TTM lag: {TTM_LAG}d, cost: {COST_BPS}bps/side")
    print(f"  FIX: analyst factors + forward labels computed on ALL stocks first")
    print(f"{'=' * 68}")


if __name__ == "__main__":
    main()
