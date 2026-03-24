"""
多因子 LightGBM 排序策略 Pipeline v2 (优化版)
=============================================
v1 → v2 改进清单:
  1. 新增 10 个技术因子 (共 20 个)
  2. 新增板块哑变量 (主板/中小板/创业板/科创板)
  3. 行业(板块)中性化标签
  4. Rank IC 因子筛选 (自动剔除无效因子)
  5. LightGBM 回归模型 (替代 LambdaRank, 更稳定)
  6. 双周换仓 + 更完善的回测指标

依赖: polars, lightgbm, numpy, scipy
"""

import polars as pl
import numpy as np
import lightgbm as lgb
from pathlib import Path
from scipy import stats
import warnings
import json
import time

warnings.filterwarnings("ignore")

# ====================== 配置 ======================
DATA_DIR = Path("e:/15py/vnpy/research_lab/daily")
OUTPUT_DIR = Path("e:/15py/vnpy/research_lab/ml_output_v2")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 因子窗口
WIN_5  = 5
WIN_10 = 10
WIN_20 = 20
WIN_60 = 60

# 标签
FORWARD_DAYS = 20

# 时间切分
TRAIN_START = "2023-01-01"
TRAIN_END   = "2024-12-31"
VALID_START = "2025-01-01"
VALID_END   = "2025-09-30"
TEST_START  = "2025-10-01"
TEST_END    = "2026-03-31"

# 回测
TOP_N = 20
REBALANCE_FREQ = "biweekly"  # "monthly" or "biweekly"

# IC 筛选阈值
IC_THRESHOLD = 0.01  # |mean IC| < 0.01 的因子剔除
# =============================================


# ──────────────────────── 板块分类 ────────────────────────
BOARD_MAP = {
    # SZSE 主板/中小板
    "000": "sz_main", "001": "sz_main", "003": "sz_sme",
    # SZSE 创业板
    "300": "chinext", "301": "chinext",
    # SSE 主板
    "600": "sse_main", "601": "sse_main", "603": "sse_main", "605": "sse_main",
    # SSE 科创板
    "688": "star", "689": "star",
    # 深圳中小板
    "002": "sz_sme",
}


def get_board(symbol: str) -> str:
    """从 vt_symbol (e.g. '000009.SZSE') 提取板块"""
    prefix = symbol[:3]
    return BOARD_MAP.get(prefix, "other")


# ──────────────────────── Step 1: 加载数据 ────────────────────────
def load_all_stocks(data_dir: Path) -> pl.DataFrame:
    parquet_files = sorted(data_dir.glob("*.parquet"))
    print(f"  [load] {len(parquet_files)} parquet files found")

    frames = []
    for f in parquet_files:
        vt_symbol = f.stem
        df = pl.read_parquet(f)
        df = df.with_columns(
            pl.lit(vt_symbol).alias("symbol"),
            pl.lit(get_board(vt_symbol)).alias("board"),
        )
        frames.append(df)

    all_df = pl.concat(frames)
    all_df = all_df.with_columns(
        pl.col("datetime").cast(pl.Date).alias("date")
    )
    # 过滤停牌
    before = len(all_df)
    all_df = all_df.filter(pl.col("volume") > 0)
    all_df = all_df.sort(["symbol", "date"])

    print(f"  [load] {len(all_df)} rows ({before - len(all_df)} halted removed)")
    print(f"  [load] {all_df['date'].min()} -> {all_df['date'].max()}, "
          f"{all_df['symbol'].n_unique()} stocks")

    # 板块分布
    board_dist = all_df.group_by("board").agg(
        pl.col("symbol").n_unique().alias("n_stocks")
    ).sort("n_stocks", descending=True)
    for row in board_dist.iter_rows(named=True):
        print(f"         {row['board']:10s}: {row['n_stocks']} stocks")

    return all_df


# ──────────────────────── Step 2: 因子计算 (20 个) ────────────────────────
def compute_factors(df: pl.DataFrame) -> pl.DataFrame:
    """
    20 个因子 = 原始 10 个 + 新增 10 个

    --- 原始因子 ---
    1.  momentum_20      20日动量
    2.  momentum_5       5日动量
    3.  volatility_20    20日波动率
    4.  turnover_mean    20日成交量均值
    5.  vol_price_div    量价背离
    6.  amplitude_20     20日振幅均值
    7.  close_ma_bias    收盘价/MA20偏离度
    8.  volume_change    成交量变化率
    9.  upper_shadow     上影线比例
    10. return_skew      20日涨跌幅偏度

    --- 新增因子 ---
    11. momentum_60      60日动量 (中期趋势)
    12. rsi_14           RSI(14)
    13. atr_20           归一化ATR(20) (风险指标)
    14. amihud_20        Amihud非流动性 (20日均值)
    15. downside_vol     下行波动率 (20日)
    16. max_drawdown_20  20日最大回撤
    17. gap_ratio        跳空缺口比例 (open/prev_close - 1)
    18. price_accel      价格加速度 (动量的动量)
    19. vol_ratio_5_20   短期/长期成交量比
    20. lower_shadow     下影线比例
    """
    t0 = time.time()
    print("  [factors] computing 20 alpha factors...")

    sym = "symbol"  # partition key

    # === 基础中间变量 ===
    df = df.with_columns(
        (pl.col("close") / pl.col("close").shift(1).over(sym) - 1)
        .alias("daily_return"),
        (pl.col("volume") / pl.col("volume").shift(1).over(sym) - 1)
        .alias("_vol_ret"),
    )

    # ===== 原始 10 因子 =====
    # 1. 20日动量
    df = df.with_columns(
        (pl.col("close") / pl.col("close").shift(WIN_20).over(sym) - 1)
        .alias("momentum_20")
    )
    # 2. 5日动量
    df = df.with_columns(
        (pl.col("close") / pl.col("close").shift(WIN_5).over(sym) - 1)
        .alias("momentum_5")
    )
    # 3. 20日波动率
    df = df.with_columns(
        pl.col("daily_return").rolling_std(window_size=WIN_20).over(sym)
        .alias("volatility_20")
    )
    # 4. 20日成交量均值
    df = df.with_columns(
        pl.col("volume").rolling_mean(window_size=WIN_20).over(sym)
        .alias("turnover_mean")
    )
    # 5. 量价背离 (-corr)
    df = df.with_columns(
        (-pl.rolling_corr("daily_return", "_vol_ret", window_size=WIN_20).over(sym))
        .alias("vol_price_div")
    )
    # 6. 20日振幅均值
    df = df.with_columns(
        ((pl.col("high") - pl.col("low")) / pl.col("close"))
        .rolling_mean(window_size=WIN_20).over(sym)
        .alias("amplitude_20")
    )
    # 7. 收盘价/MA20偏离度
    df = df.with_columns(
        (pl.col("close") / pl.col("close").rolling_mean(window_size=WIN_20).over(sym) - 1)
        .alias("close_ma_bias")
    )
    # 8. 成交量变化率
    df = df.with_columns(
        (pl.col("volume") / pl.col("volume").rolling_mean(window_size=WIN_20).over(sym) - 1)
        .alias("volume_change")
    )
    # 9. 上影线比例
    df = df.with_columns(
        (
            (pl.col("high") - pl.max_horizontal("open", "close"))
            / (pl.col("high") - pl.col("low")).clip(lower_bound=1e-8)
        ).alias("upper_shadow")
    )
    # 10. 20日偏度
    df = df.with_columns(
        pl.col("daily_return").rolling_mean(window_size=WIN_20).over(sym).alias("_rm"),
        pl.col("daily_return").rolling_std(window_size=WIN_20).over(sym).alias("_rs"),
    )
    df = df.with_columns(
        ((pl.col("daily_return") - pl.col("_rm")) / pl.col("_rs").clip(lower_bound=1e-8))
        .pow(3)
        .rolling_mean(window_size=WIN_20).over(sym)
        .alias("return_skew")
    )
    df = df.drop(["_rm", "_rs"])

    # ===== 新增 10 因子 =====

    # 11. 60日动量 (中期趋势)
    df = df.with_columns(
        (pl.col("close") / pl.col("close").shift(WIN_60).over(sym) - 1)
        .alias("momentum_60")
    )

    # 12. RSI(14) = 100 - 100/(1 + avg_gain/avg_loss)
    df = df.with_columns(
        pl.col("daily_return").clip(lower_bound=0).rolling_mean(window_size=14).over(sym)
        .alias("_avg_gain"),
        (-pl.col("daily_return").clip(upper_bound=0)).rolling_mean(window_size=14).over(sym)
        .alias("_avg_loss"),
    )
    df = df.with_columns(
        (100 - 100 / (1 + pl.col("_avg_gain") / pl.col("_avg_loss").clip(lower_bound=1e-8)))
        .alias("rsi_14")
    )
    df = df.drop(["_avg_gain", "_avg_loss"])

    # 13. 归一化 ATR(20) = ATR / close
    # ATR = rolling_mean(max(high-low, |high-prev_close|, |low-prev_close|))
    df = df.with_columns(
        pl.col("close").shift(1).over(sym).alias("_prev_close")
    )
    df = df.with_columns(
        pl.max_horizontal(
            pl.col("high") - pl.col("low"),
            (pl.col("high") - pl.col("_prev_close")).abs(),
            (pl.col("low") - pl.col("_prev_close")).abs(),
        ).alias("_tr")
    )
    df = df.with_columns(
        (pl.col("_tr").rolling_mean(window_size=WIN_20).over(sym) / pl.col("close"))
        .alias("atr_20")
    )
    df = df.drop(["_prev_close", "_tr"])

    # 14. Amihud 非流动性 (|return| / turnover, 20日均值)
    df = df.with_columns(
        (
            pl.col("daily_return").abs()
            / (pl.col("turnover").clip(lower_bound=1.0))
            * 1e8  # 缩放到合理量级
        )
        .rolling_mean(window_size=WIN_20).over(sym)
        .alias("amihud_20")
    )

    # 15. 下行波动率 (只算负收益的 std)
    df = df.with_columns(
        pl.col("daily_return").clip(upper_bound=0)
        .pow(2)
        .rolling_mean(window_size=WIN_20).over(sym)
        .sqrt()
        .alias("downside_vol")
    )

    # 16. 20日最大回撤
    df = df.with_columns(
        (pl.col("close").rolling_max(window_size=WIN_20).over(sym)).alias("_rolling_max")
    )
    df = df.with_columns(
        (1 - pl.col("close") / pl.col("_rolling_max")).alias("max_drawdown_20")
    )
    df = df.drop(["_rolling_max"])

    # 17. 跳空缺口 (open / prev_close - 1)
    df = df.with_columns(
        (pl.col("open") / pl.col("close").shift(1).over(sym) - 1)
        .alias("gap_ratio")
    )

    # 18. 价格加速度 (动量的动量: mom5 - mom5_lag5)
    df = df.with_columns(
        (pl.col("momentum_5") - pl.col("momentum_5").shift(WIN_5).over(sym))
        .alias("price_accel")
    )

    # 19. 短期/长期成交量比 (vol_ma5 / vol_ma20)
    df = df.with_columns(
        (
            pl.col("volume").rolling_mean(window_size=WIN_5).over(sym)
            / pl.col("volume").rolling_mean(window_size=WIN_20).over(sym).clip(lower_bound=1.0)
        ).alias("vol_ratio_5_20")
    )

    # 20. 下影线比例
    df = df.with_columns(
        (
            (pl.min_horizontal("open", "close") - pl.col("low"))
            / (pl.col("high") - pl.col("low")).clip(lower_bound=1e-8)
        ).alias("lower_shadow")
    )

    # 清理临时列
    df = df.drop(["_vol_ret"])

    elapsed = time.time() - t0
    print(f"  [factors] 20 factors computed in {elapsed:.1f}s")
    return df


# 全部因子列名
ALL_FACTOR_COLS = [
    # 原始 10
    "momentum_20", "momentum_5", "volatility_20", "turnover_mean",
    "vol_price_div", "amplitude_20", "close_ma_bias", "volume_change",
    "upper_shadow", "return_skew",
    # 新增 10
    "momentum_60", "rsi_14", "atr_20", "amihud_20", "downside_vol",
    "max_drawdown_20", "gap_ratio", "price_accel", "vol_ratio_5_20",
    "lower_shadow",
]

# 板块哑变量
BOARD_DUMMY_COLS = [
    "board_chinext", "board_star", "board_sse_main", "board_sz_sme",
]


# ──────────────────────── Step 3: 板块哑变量 ────────────────────────
def add_board_dummies(df: pl.DataFrame) -> pl.DataFrame:
    """One-hot 编码板块 (省略 sz_main 作为基准类)"""
    print("  [board] adding board dummy variables...")
    boards = ["chinext", "star", "sse_main", "sz_sme"]
    for b in boards:
        df = df.with_columns(
            (pl.col("board") == b).cast(pl.Float64).alias(f"board_{b}")
        )
    return df


# ──────────────────────── Step 4: 截面 Rank 标准化 ────────────────────────
def cross_sectional_rank(df: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    """截面 Rank → [0, 1]"""
    print(f"  [rank] normalizing {len(cols)} factors cross-sectionally...")
    for col in cols:
        rank_col = f"{col}_rank"
        df = df.with_columns(
            (
                pl.col(col).rank(method="average").over("date")
                / pl.col(col).count().over("date")
            ).alias(rank_col)
        )
    return df


# ──────────────────────── Step 5: 标签 (行业中性化) ────────────────────────
def generate_labels(df: pl.DataFrame) -> pl.DataFrame:
    """
    标签1: label_fwd_return = 原始未来20日收益率
    标签2: label_neutral     = 板块中性化收益率 (减去板块均值)
    """
    print("  [label] generating forward return labels...")

    # 原始标签
    df = df.with_columns(
        (pl.col("close").shift(-FORWARD_DAYS).over("symbol") / pl.col("close") - 1)
        .alias("label_fwd_return")
    )

    # 板块中性化: 每天每板块的平均收益率
    df = df.with_columns(
        pl.col("label_fwd_return")
        .mean()
        .over(["date", "board"])
        .alias("_board_mean_ret")
    )
    df = df.with_columns(
        (pl.col("label_fwd_return") - pl.col("_board_mean_ret"))
        .alias("label_neutral")
    )
    df = df.drop(["_board_mean_ret"])

    valid = df.filter(pl.col("label_neutral").is_not_null())
    print(f"  [label] {len(valid)}/{len(df)} rows have valid labels")
    return df


# ──────────────────────── Step 6: Rank IC 因子筛选 ────────────────────────
def compute_rank_ic(df: pl.DataFrame, factor_cols: list[str],
                    label_col: str = "label_neutral") -> dict:
    """
    计算每个因子的截面 Rank IC (Spearman相关)
    返回 {factor_name: {"mean_ic": float, "ic_ir": float, "pct_positive": float}}
    """
    print(f"  [IC] computing Rank IC for {len(factor_cols)} factors...")

    # 过滤有效行
    valid = df.filter(pl.col(label_col).is_not_null())
    for col in factor_cols:
        valid = valid.filter(pl.col(col).is_not_null())

    dates = sorted(valid["date"].unique().to_list())
    ic_results = {col: [] for col in factor_cols}

    for d in dates:
        day_df = valid.filter(pl.col("date") == d)
        if len(day_df) < 30:  # 至少30只股票
            continue
        label_arr = day_df[label_col].to_numpy()
        for col in factor_cols:
            factor_arr = day_df[col].to_numpy()
            # Spearman rank correlation
            corr, _ = stats.spearmanr(factor_arr, label_arr)
            if not np.isnan(corr):
                ic_results[col].append(corr)

    summary = {}
    for col in factor_cols:
        ics = np.array(ic_results[col])
        if len(ics) == 0:
            summary[col] = {"mean_ic": 0.0, "ic_ir": 0.0, "pct_positive": 0.0}
            continue
        mean_ic = ics.mean()
        ic_std = ics.std()
        ic_ir = mean_ic / (ic_std + 1e-8)  # IC信息比率
        pct_pos = (ics > 0).mean()
        summary[col] = {
            "mean_ic": round(float(mean_ic), 4),
            "ic_ir": round(float(ic_ir), 4),
            "pct_positive": round(float(pct_pos), 4),
        }

    # 打印并排序
    print(f"\n  {'Factor':<24s} {'Mean IC':>8s} {'IC_IR':>8s} {'%Pos':>6s}  Status")
    print("  " + "-" * 60)
    for col, v in sorted(summary.items(), key=lambda x: -abs(x[1]["mean_ic"])):
        keep = "KEEP" if abs(v["mean_ic"]) >= IC_THRESHOLD else "DROP"
        marker = "  " if keep == "KEEP" else "xx"
        print(f"  {marker} {col:<22s} {v['mean_ic']:>+8.4f} {v['ic_ir']:>8.3f} "
              f"{v['pct_positive']:>5.1%}")

    return summary


def filter_factors_by_ic(ic_summary: dict, threshold: float = IC_THRESHOLD) -> list[str]:
    """根据 IC 筛选因子"""
    kept = [col for col, v in ic_summary.items()
            if abs(v["mean_ic"]) >= threshold]
    print(f"\n  [IC] kept {len(kept)}/{len(ic_summary)} factors (|mean IC| >= {threshold})")
    return kept


# ──────────────────────── Step 7: 数据切分 ────────────────────────
def split_dataset(df: pl.DataFrame):
    print("  [split] time-series splitting...")

    def _filter_date(d, start, end):
        return d.filter(
            (pl.col("date") >= pl.lit(start).str.to_date("%Y-%m-%d")) &
            (pl.col("date") <= pl.lit(end).str.to_date("%Y-%m-%d"))
        )

    train = _filter_date(df, TRAIN_START, TRAIN_END)
    valid = _filter_date(df, VALID_START, VALID_END)
    test  = _filter_date(df, TEST_START, TEST_END)

    for name, d in [("train", train), ("valid", valid), ("test", test)]:
        print(f"  [split] {name:5s}: {len(d):>7,} rows, "
              f"{d['date'].min()} -> {d['date'].max()}")

    return train, valid, test


# ──────────────────────── Step 8: 准备训练数据 ────────────────────────
def prepare_data(df: pl.DataFrame, feature_cols: list[str],
                 label_col: str = "label_neutral"):
    """清洗 + 提取 X, y, groups"""
    df_clean = df.filter(pl.col(label_col).is_not_null())
    for col in feature_cols:
        df_clean = df_clean.filter(pl.col(col).is_not_null())

    X = df_clean.select(feature_cols).to_numpy().astype(np.float32)
    y = df_clean[label_col].to_numpy().astype(np.float32)
    groups = df_clean.group_by("date", maintain_order=True).len()["len"].to_numpy()

    return X, y, groups, df_clean


# ──────────────────────── Step 9: 模型训练 ────────────────────────
def train_model(X_train, y_train, group_train,
                X_valid, y_valid, group_valid,
                feature_names: list[str]):
    """
    v2 策略: 同时训练 Regression + LambdaRank, 取验证集更优的
    回归模型直接预测收益率, 天然支持连续标签
    """
    print("\n  [train] training LightGBM models...")
    print(f"  [train] X_train: {X_train.shape}, groups={len(group_train)}")
    print(f"  [train] X_valid: {X_valid.shape}, groups={len(group_valid)}")

    # ---- Model A: Regression (pointwise) ----
    print("\n  --- Model A: Regression ---")
    train_set_reg = lgb.Dataset(X_train, label=y_train,
                                feature_name=feature_names)
    valid_set_reg = lgb.Dataset(X_valid, label=y_valid,
                                feature_name=feature_names, reference=train_set_reg)

    params_reg = {
        "objective": "huber",       # Huber loss, 对异常值更稳健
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

    model_reg = lgb.train(
        params_reg, train_set_reg,
        num_boost_round=1500,
        valid_sets=[train_set_reg, valid_set_reg],
        valid_names=["train", "valid"],
        callbacks=[
            lgb.log_evaluation(period=100),
            lgb.early_stopping(stopping_rounds=80, first_metric_only=True),
        ],
    )

    # ---- Model B: LambdaRank ----
    print("\n  --- Model B: LambdaRank ---")
    # 离散化标签 → 5档
    def discretize(y, groups):
        y_disc = np.zeros_like(y, dtype=np.int32)
        idx = 0
        for g in groups:
            seg = y[idx:idx+g]
            # 用 percentile 分5档
            pcts = stats.rankdata(seg, method="average") / g * 5
            y_disc[idx:idx+g] = np.clip(pcts.astype(np.int32), 0, 4)
            idx += g
        return y_disc

    y_train_disc = discretize(y_train, group_train)
    y_valid_disc = discretize(y_valid, group_valid)

    train_set_rank = lgb.Dataset(X_train, label=y_train_disc, group=group_train,
                                 feature_name=feature_names)
    valid_set_rank = lgb.Dataset(X_valid, label=y_valid_disc, group=group_valid,
                                 feature_name=feature_names, reference=train_set_rank)

    params_rank = {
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

    model_rank = lgb.train(
        params_rank, train_set_rank,
        num_boost_round=1500,
        valid_sets=[train_set_rank, valid_set_rank],
        valid_names=["train", "valid"],
        callbacks=[
            lgb.log_evaluation(period=100),
            lgb.early_stopping(stopping_rounds=80, first_metric_only=True),
        ],
    )

    # ---- 选择更好的模型: 用验证集的截面 Rank IC ----
    pred_reg = model_reg.predict(X_valid)
    pred_rank = model_rank.predict(X_valid)

    def eval_rank_ic(pred, y_true, groups):
        ics = []
        idx = 0
        for g in groups:
            if g < 20:
                idx += g
                continue
            corr, _ = stats.spearmanr(pred[idx:idx+g], y_true[idx:idx+g])
            if not np.isnan(corr):
                ics.append(corr)
            idx += g
        return np.mean(ics) if ics else 0.0

    ic_reg = eval_rank_ic(pred_reg, y_valid, group_valid)
    ic_rank = eval_rank_ic(pred_rank, y_valid, group_valid)

    print(f"\n  [train] Validation Rank IC:")
    print(f"          Regression:  {ic_reg:+.4f}")
    print(f"          LambdaRank: {ic_rank:+.4f}")

    if ic_reg >= ic_rank:
        best_model = model_reg
        best_name = "Regression"
    else:
        best_model = model_rank
        best_name = "LambdaRank"

    print(f"  [train] ** Selected: {best_name} **")

    # 保存
    model_path = OUTPUT_DIR / "lgbm_best.txt"
    best_model.save_model(str(model_path))
    print(f"  [train] model saved: {model_path}")

    # 特征重要性
    importance = best_model.feature_importance(importance_type="gain")
    print(f"\n  Feature Importance (top 10):")
    pairs = sorted(zip(feature_names, importance), key=lambda x: -x[1])
    for name, imp in pairs[:10]:
        bar = "#" * int(imp / max(importance) * 30)
        print(f"    {name:<26s} {imp:>8.0f} {bar}")

    return best_model, best_name


# ──────────────────────── Step 10: 回测 ────────────────────────
def backtest(test_df: pl.DataFrame, model, feature_cols: list[str],
             top_n: int = 20, freq: str = "biweekly"):
    """
    改进回测:
    - 支持月频/双周频
    - 计算日度净值曲线
    - 更多统计指标
    """
    print(f"\n  [backtest] top-{top_n}, freq={freq}")

    # 清洗
    test_clean = test_df.filter(pl.col("label_fwd_return").is_not_null())
    for col in feature_cols:
        test_clean = test_clean.filter(pl.col(col).is_not_null())

    if len(test_clean) == 0:
        print("  [backtest] no valid test data!")
        return None

    # 预测
    X_test = test_clean.select(feature_cols).to_numpy().astype(np.float32)
    scores = model.predict(X_test)
    test_clean = test_clean.with_columns(pl.Series("pred_score", scores))

    # 获取换仓日
    all_dates = sorted(test_clean["date"].unique().to_list())

    if freq == "monthly":
        # 每月第一个交易日
        test_clean_tmp = test_clean.with_columns(
            pl.col("date").dt.strftime("%Y-%m").alias("month")
        )
        rebalance_dates = (
            test_clean_tmp.group_by("month")
            .agg(pl.col("date").min().alias("rb_date"))
            .sort("month")
        )["rb_date"].to_list()
    elif freq == "biweekly":
        # 每两周（约每10个交易日）换仓一次
        rebalance_dates = [all_dates[i] for i in range(0, len(all_dates), 10)]
    else:
        rebalance_dates = all_dates  # daily

    print(f"  [backtest] {len(rebalance_dates)} rebalance dates")

    # 逐期换仓
    period_results = []

    for i, rb_date in enumerate(rebalance_dates):
        day_df = test_clean.filter(pl.col("date") == rb_date)
        if len(day_df) < top_n:
            continue

        top_stocks = day_df.sort("pred_score", descending=True).head(top_n)
        bottom_stocks = day_df.sort("pred_score", descending=True).tail(top_n)

        port_ret = top_stocks["label_fwd_return"].mean()
        bench_ret = day_df["label_fwd_return"].mean()
        bottom_ret = bottom_stocks["label_fwd_return"].mean()
        long_short_ret = port_ret - bottom_ret

        period_results.append({
            "date": str(rb_date),
            "portfolio": float(port_ret),
            "benchmark": float(bench_ret),
            "excess": float(port_ret - bench_ret),
            "long_short": float(long_short_ret),
            "n_stocks": int(len(day_df)),
            "top5": top_stocks["symbol"].head(5).to_list(),
        })

    if not period_results:
        print("  [backtest] no valid periods!")
        return None

    # ──── 汇总统计 ────
    port_rets = np.array([r["portfolio"] for r in period_results])
    bench_rets = np.array([r["benchmark"] for r in period_results])
    excess_rets = np.array([r["excess"] for r in period_results])
    ls_rets = np.array([r["long_short"] for r in period_results])

    cum_port = np.prod(1 + port_rets) - 1
    cum_bench = np.prod(1 + bench_rets) - 1
    cum_excess = cum_port - cum_bench
    cum_ls = np.prod(1 + ls_rets) - 1

    win_rate = (excess_rets > 0).mean()
    ic_ir = excess_rets.mean() / (excess_rets.std() + 1e-8) * np.sqrt(
        252 / max(FORWARD_DAYS, 10))  # 年化

    # 累计净值序列 → max drawdown
    cum_nav = np.cumprod(1 + port_rets)
    running_max = np.maximum.accumulate(cum_nav)
    drawdowns = 1 - cum_nav / running_max
    max_dd = drawdowns.max()

    # Sharpe (简化)
    annualized_ret = (1 + cum_port) ** (252 / (len(port_rets) * FORWARD_DAYS)) - 1
    annualized_vol = port_rets.std() * np.sqrt(252 / FORWARD_DAYS)
    sharpe = annualized_ret / (annualized_vol + 1e-8)

    print(f"\n  {'='*60}")
    print(f"  BACKTEST RESULTS  ({freq}, top-{top_n})")
    print(f"  {'='*60}")
    print(f"  Period:        {period_results[0]['date']} -> {period_results[-1]['date']}")
    print(f"  Rebalances:    {len(period_results)}")
    print(f"  Portfolio cum: {cum_port:>+8.2%}")
    print(f"  Benchmark cum: {cum_bench:>+8.2%}")
    print(f"  Excess cum:    {cum_excess:>+8.2%}")
    print(f"  Long-Short:    {cum_ls:>+8.2%}")
    print(f"  Win rate:      {win_rate:>8.1%}")
    print(f"  Info Ratio:    {ic_ir:>8.2f}")
    print(f"  Max Drawdown:  {max_dd:>8.2%}")
    print(f"  Sharpe (ann):  {sharpe:>8.2f}")
    print(f"  {'='*60}")

    # 打印每期详情
    print(f"\n  Date          Port      Bench     Excess    L/S")
    print(f"  {'-'*55}")
    for r in period_results:
        flag = "+" if r["excess"] > 0 else " "
        print(f"  {r['date']}  {r['portfolio']:>+7.2%}  {r['benchmark']:>+7.2%}  "
              f"{flag}{r['excess']:>+6.2%}  {r['long_short']:>+7.2%}")

    # 保存
    result_data = {
        "config": {
            "freq": freq,
            "top_n": top_n,
            "forward_days": FORWARD_DAYS,
            "n_factors": len(feature_cols),
        },
        "summary": {
            "cum_portfolio": round(cum_port, 4),
            "cum_benchmark": round(cum_bench, 4),
            "cum_excess": round(cum_excess, 4),
            "cum_long_short": round(cum_ls, 4),
            "win_rate": round(float(win_rate), 4),
            "info_ratio": round(float(ic_ir), 4),
            "max_drawdown": round(float(max_dd), 4),
            "sharpe": round(float(sharpe), 4),
        },
        "periods": period_results,
    }

    result_path = OUTPUT_DIR / f"backtest_{freq}.json"
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(result_data, f, ensure_ascii=False, indent=2)
    print(f"\n  [backtest] saved: {result_path}")

    return result_data


# ──────────────────────── Main ────────────────────────
def main():
    t_start = time.time()
    print("=" * 65)
    print("   Multi-Factor LightGBM Strategy Pipeline v2")
    print("=" * 65)

    # 1. Load
    print("\n[Step 1/8] Load data")
    df = load_all_stocks(DATA_DIR)

    # 2. Factors
    print("\n[Step 2/8] Compute 20 alpha factors")
    df = compute_factors(df)

    # 3. Board dummies
    print("\n[Step 3/8] Board dummy variables")
    df = add_board_dummies(df)

    # 4. Cross-sectional rank
    print("\n[Step 4/8] Cross-sectional rank normalization")
    df = cross_sectional_rank(df, ALL_FACTOR_COLS)

    # 5. Labels (board-neutral)
    print("\n[Step 5/8] Generate labels (board-neutral)")
    df = generate_labels(df)

    # 保存因子表
    factor_path = OUTPUT_DIR / "factor_table_v2.parquet"
    df.write_parquet(factor_path)
    print(f"  [save] factor table: {factor_path}")

    # 6. Rank IC 筛选
    print("\n[Step 6/8] Factor IC screening")
    rank_factor_cols = [f"{c}_rank" for c in ALL_FACTOR_COLS]
    all_feature_cols = rank_factor_cols + BOARD_DUMMY_COLS

    # 只对训练+验证期做 IC 分析
    ic_df = df.filter(
        pl.col("date") <= pl.lit(VALID_END).str.to_date("%Y-%m-%d")
    )
    ic_summary = compute_rank_ic(ic_df, all_feature_cols, label_col="label_neutral")

    kept_factors = filter_factors_by_ic(ic_summary, IC_THRESHOLD)
    # 板块哑变量始终保留
    for bc in BOARD_DUMMY_COLS:
        if bc not in kept_factors:
            kept_factors.append(bc)

    # 保存 IC 结果
    ic_path = OUTPUT_DIR / "ic_analysis.json"
    with open(ic_path, "w", encoding="utf-8") as f:
        json.dump(ic_summary, f, ensure_ascii=False, indent=2)
    print(f"  [save] IC analysis: {ic_path}")

    # 7. Split + Train
    print("\n[Step 7/8] Split & Train")
    train_df, valid_df, test_df = split_dataset(df)

    X_train, y_train, g_train, _ = prepare_data(train_df, kept_factors, "label_neutral")
    X_valid, y_valid, g_valid, _ = prepare_data(valid_df, kept_factors, "label_neutral")

    model, model_name = train_model(
        X_train, y_train, g_train,
        X_valid, y_valid, g_valid,
        feature_names=kept_factors,
    )

    # 8. Backtest
    print("\n[Step 8/8] Backtest")
    # 双周频
    result_bw = backtest(test_df, model, kept_factors, top_n=TOP_N, freq="biweekly")
    # 月频也跑一次做对比
    print("\n  --- Monthly comparison ---")
    result_mo = backtest(test_df, model, kept_factors, top_n=TOP_N, freq="monthly")

    elapsed = time.time() - t_start
    print(f"\n{'='*65}")
    print(f"  Pipeline v2 complete! ({elapsed:.1f}s)")
    print(f"  Selected model: {model_name}")
    print(f"  Output dir:     {OUTPUT_DIR}")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()
