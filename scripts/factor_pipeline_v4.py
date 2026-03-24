"""
多因子 LightGBM Pipeline v4 (Tushare 数据版)
=============================================
v3 → v4 改进:
  1. 数据源升级: Tushare 全A日频宽表 (stock_daily.parquet)
  2. 选股池: 中证1000 (000852.SH) 成分股 (每月动态调仓)
  3. 行业中性化: 中信一级行业 (ci_l1_daily.parquet)
  4. 前复权处理: 使用 adj_factor 做滚动前复权
  5. 新增市值因子: ln(total_mv)
  6. 因子体系: 20 技术 + 7 基本面/规模因子 = 27 因子
  7. 数据格式: Tushare 000001.SZ (非 BaoStock sh.000001)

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
DATA_DIR = Path("e:/15py/vnpy/data")
STOCK_PATH = DATA_DIR / "stock_daily.parquet"
CSI1000_PATH = DATA_DIR / "index_daily" / "000852.SH.parquet"
INDUSTRY_PATH = DATA_DIR / "ci_l1_daily.parquet"
OUTPUT_DIR = Path("e:/15py/vnpy/research_lab/ml_output_v4")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

WIN_5, WIN_10, WIN_20, WIN_60 = 5, 10, 20, 60
FORWARD_DAYS = 20

TRAIN_START, TRAIN_END = "2018-01-01", "2024-06-30"
VALID_START, VALID_END = "2024-07-01", "2025-06-30"
TEST_START, TEST_END = "2025-07-01", "2026-03-31"

TOP_N = 30
IC_THRESHOLD = 0.01
# =============================================


# ──────────────────────── 1. 构建中证1000成分股映射 ────────────────────────
def build_universe(csi_path: Path) -> pl.DataFrame:
    """
    从中证1000指数日频数据中提取每日成分股列表,
    展开为 (date, ts_code) 对照表.
    """
    print("  [universe] loading CSI1000 constituents...")
    idx = pl.read_parquet(csi_path)
    idx = idx.filter(pl.col("con_codes").is_not_null())
    idx = idx.with_columns(
        pl.col("trade_date").cast(pl.Date).alias("date")
    )

    # 展开 con_codes List[str] → 每行一只股票
    universe = idx.select(["date", "con_codes"]).explode("con_codes")
    universe = universe.rename({"con_codes": "ts_code"})

    print(f"  [universe] {universe['date'].n_unique()} dates, "
          f"{universe['ts_code'].n_unique()} unique stocks")
    return universe


# ──────────────────────── 2. 构建中信一级行业映射 ────────────────────────
def build_industry_map(ind_path: Path) -> pl.DataFrame:
    """
    从 ci_l1_daily 中提取 (date, ts_code, industry),
    展开 con_codes 得到每日每股的行业归属.
    """
    print("  [industry] loading CITIC L1 industry mapping...")
    ind = pl.read_parquet(ind_path, columns=["trade_date", "l1_name", "con_codes"])
    ind = ind.filter(pl.col("con_codes").is_not_null())
    ind = ind.with_columns(
        pl.col("trade_date").cast(pl.Date).alias("date")
    )

    # 展开
    ind_map = ind.select(["date", "l1_name", "con_codes"]).explode("con_codes")
    ind_map = ind_map.rename({"con_codes": "ts_code", "l1_name": "industry"})

    n_ind = ind_map["industry"].n_unique()
    print(f"  [industry] {n_ind} industries, {len(ind_map):,} records")
    return ind_map


# ──────────────────────── 3. 加载股票数据 + 前复权 ────────────────────────
def load_stock_data() -> pl.DataFrame:
    """
    加载全A日频数据, 做前复权处理.
    前复权公式: adj_price = raw_price * (adj_factor / latest_adj_factor_per_stock)
    但由于我们只用 close 做收益率计算, 且 pct_chg 已经是真实涨跌幅,
    所以对价格类字段做前复权, 涨跌幅直接用 pct_chg.
    """
    print("  [load] reading stock_daily.parquet (this may take a moment)...")
    t0 = time.time()
    df = pl.read_parquet(STOCK_PATH)
    print(f"  [load] {len(df):,} rows loaded in {time.time()-t0:.1f}s")

    # 转换日期
    df = df.with_columns(
        pl.col("trade_date").cast(pl.Date).alias("date")
    )

    # 过滤: 去掉停牌(vol=0) + ST股
    before = len(df)
    df = df.filter(
        (pl.col("vol") > 0) & (pl.col("is_st") == 0)
    )
    print(f"  [load] {len(df):,} rows after removing {before - len(df):,} halted/ST")

    # 前复权: 每只股票的 latest adj_factor
    df = df.sort(["ts_code", "date"])
    df = df.with_columns(
        pl.col("adj_factor").last().over("ts_code").alias("_latest_adj")
    )
    df = df.with_columns(
        (pl.col("adj_factor") / pl.col("_latest_adj")).alias("_adj_mult")
    )

    # 对价格字段做前复权
    px_cols = ["open", "high", "low", "close", "pre_close"]
    for col in px_cols:
        df = df.with_columns(
            (pl.col(col) * pl.col("_adj_mult")).alias(col)
        )

    df = df.drop(["_latest_adj", "_adj_mult"])

    print(f"  [load] {df['date'].min()} -> {df['date'].max()}, "
          f"{df['ts_code'].n_unique()} stocks, forward-adjusted")
    return df


# ──────────────────────── 4. 组装: 选股池 + 行业 ────────────────────────
def assemble_data(df: pl.DataFrame, universe: pl.DataFrame,
                  ind_map: pl.DataFrame) -> pl.DataFrame:
    """
    1. inner join universe → 只保留中证1000成分股
    2. left join industry → 添加行业标签
    """
    print("  [assemble] joining universe + industry...")
    before = df["ts_code"].n_unique()

    # 限制选股池
    df = df.join(universe, on=["date", "ts_code"], how="inner")
    print(f"  [assemble] {before} stocks -> {df['ts_code'].n_unique()} "
          f"(CSI1000), {len(df):,} rows")

    # 添加行业
    df = df.join(ind_map.select(["date", "ts_code", "industry"]),
                 on=["date", "ts_code"], how="left")
    no_ind = df.filter(pl.col("industry").is_null())
    if len(no_ind) > 0:
        print(f"  [assemble] WARNING: {len(no_ind):,} rows without industry, filling 'Unknown'")
        df = df.with_columns(pl.col("industry").fill_null("Unknown"))

    print(f"  [assemble] {df['industry'].n_unique()} industries")
    return df


# ──────────────────────── 5. 因子计算 ────────────────────────
def compute_factors(df: pl.DataFrame) -> pl.DataFrame:
    """
    27 个因子:
    - 20 个技术因子 (同 v3, 适配 Tushare 字段名)
    - 7 个基本面/规模因子 (EP, BP, SP, turnover, PE变化, turnover变化, ln_mv)
    """
    t0 = time.time()
    print("  [factors] computing 27 factors...")
    sym = "ts_code"

    # === 基础: 日收益率 ===
    # pct_chg 是百分比形式, 转成小数
    df = df.with_columns(
        (pl.col("pct_chg") / 100.0).alias("daily_return"),
    )

    # volume 变化率 (vol 是手)
    df = df.with_columns(
        (pl.col("vol") / pl.col("vol").shift(1).over(sym) - 1).alias("_vol_ret"),
    )

    # ===== 技术因子 (20个) =====

    # 动量
    df = df.with_columns(
        (pl.col("close") / pl.col("close").shift(WIN_20).over(sym) - 1).alias("momentum_20"),
        (pl.col("close") / pl.col("close").shift(WIN_5).over(sym) - 1).alias("momentum_5"),
        (pl.col("close") / pl.col("close").shift(WIN_60).over(sym) - 1).alias("momentum_60"),
    )

    # 波动率 + 成交量均值
    df = df.with_columns(
        pl.col("daily_return").rolling_std(window_size=WIN_20).over(sym).alias("volatility_20"),
        pl.col("vol").rolling_mean(window_size=WIN_20).over(sym).alias("turnover_mean"),
    )

    # 量价背离
    df = df.with_columns(
        (-pl.rolling_corr("daily_return", "_vol_ret", window_size=WIN_20).over(sym))
        .alias("vol_price_div"),
    )

    # 振幅
    df = df.with_columns(
        ((pl.col("high") - pl.col("low")) / pl.col("close"))
        .rolling_mean(window_size=WIN_20).over(sym).alias("amplitude_20"),
    )

    # 均线偏离
    df = df.with_columns(
        (pl.col("close") / pl.col("close").rolling_mean(window_size=WIN_20).over(sym) - 1)
        .alias("close_ma_bias"),
    )

    # 成交量变化
    df = df.with_columns(
        (pl.col("vol") / pl.col("vol").rolling_mean(window_size=WIN_20).over(sym) - 1)
        .alias("volume_change"),
    )

    # 上影线
    df = df.with_columns(
        ((pl.col("high") - pl.max_horizontal("open", "close"))
         / (pl.col("high") - pl.col("low")).clip(lower_bound=1e-8)).alias("upper_shadow"),
    )

    # 偏度
    df = df.with_columns(
        pl.col("daily_return").rolling_mean(window_size=WIN_20).over(sym).alias("_rm"),
        pl.col("daily_return").rolling_std(window_size=WIN_20).over(sym).alias("_rs"),
    )
    df = df.with_columns(
        ((pl.col("daily_return") - pl.col("_rm")) / pl.col("_rs").clip(lower_bound=1e-8))
        .pow(3).rolling_mean(window_size=WIN_20).over(sym).alias("return_skew"),
    )
    df = df.drop(["_rm", "_rs"])

    # RSI
    df = df.with_columns(
        pl.col("daily_return").clip(lower_bound=0).rolling_mean(window_size=14).over(sym).alias("_ag"),
        (-pl.col("daily_return").clip(upper_bound=0)).rolling_mean(window_size=14).over(sym).alias("_al"),
    )
    df = df.with_columns(
        (100 - 100 / (1 + pl.col("_ag") / pl.col("_al").clip(lower_bound=1e-8))).alias("rsi_14"),
    )
    df = df.drop(["_ag", "_al"])

    # ATR
    df = df.with_columns(pl.col("close").shift(1).over(sym).alias("_pc"))
    df = df.with_columns(
        pl.max_horizontal(
            pl.col("high") - pl.col("low"),
            (pl.col("high") - pl.col("_pc")).abs(),
            (pl.col("low") - pl.col("_pc")).abs(),
        ).alias("_tr"),
    )
    df = df.with_columns(
        (pl.col("_tr").rolling_mean(window_size=WIN_20).over(sym) / pl.col("close")).alias("atr_20"),
    )
    df = df.drop(["_pc", "_tr"])

    # Amihud 非流动性 (|ret| / amount, amount 单位: 千元)
    df = df.with_columns(
        (pl.col("daily_return").abs() / pl.col("amount").clip(lower_bound=1.0) * 1e6)
        .rolling_mean(window_size=WIN_20).over(sym).alias("amihud_20"),
    )

    # 下行波动率
    df = df.with_columns(
        pl.col("daily_return").clip(upper_bound=0).pow(2)
        .rolling_mean(window_size=WIN_20).over(sym).sqrt().alias("downside_vol"),
    )

    # 跳空
    df = df.with_columns(
        (pl.col("open") / pl.col("close").shift(1).over(sym) - 1).alias("gap_ratio"),
    )

    # 价格加速度
    df = df.with_columns(
        (pl.col("momentum_5") - pl.col("momentum_5").shift(WIN_5).over(sym)).alias("price_accel"),
    )

    # 短长期量比
    df = df.with_columns(
        (pl.col("vol").rolling_mean(window_size=WIN_5).over(sym)
         / pl.col("vol").rolling_mean(window_size=WIN_20).over(sym).clip(lower_bound=1.0))
        .alias("vol_ratio_5_20"),
    )

    # 下影线
    df = df.with_columns(
        ((pl.min_horizontal("open", "close") - pl.col("low"))
         / (pl.col("high") - pl.col("low")).clip(lower_bound=1e-8)).alias("lower_shadow"),
    )

    # ===== 基本面/规模因子 (7个) =====

    # F1. EP = 1/PE_TTM (earnings yield)
    df = df.with_columns(
        pl.when(pl.col("pe_ttm") > 0)
        .then(1.0 / pl.col("pe_ttm"))
        .otherwise(0.0)
        .alias("ep_ttm"),
    )

    # F2. BP = 1/PB
    df = df.with_columns(
        pl.when(pl.col("pb") > 0)
        .then(1.0 / pl.col("pb"))
        .otherwise(0.0)
        .alias("bp"),
    )

    # F3. SP = 1/PS_TTM
    df = df.with_columns(
        pl.when(pl.col("ps_ttm") > 0)
        .then(1.0 / pl.col("ps_ttm"))
        .otherwise(0.0)
        .alias("sp_ttm"),
    )

    # F4. 换手率 20日均值 (用自由流通换手率)
    df = df.with_columns(
        pl.col("turnover_rate_f").rolling_mean(window_size=WIN_20).over(sym)
        .alias("turn_rate_ma20"),
    )

    # F5. PE 变化率
    df = df.with_columns(
        pl.when(pl.col("pe_ttm").shift(WIN_20).over(sym) > 0)
        .then(pl.col("pe_ttm") / pl.col("pe_ttm").shift(WIN_20).over(sym) - 1)
        .otherwise(0.0)
        .alias("pe_change_20"),
    )

    # F6. 换手率变化
    df = df.with_columns(
        (pl.col("turnover_rate_f")
         / pl.col("turnover_rate_f").rolling_mean(window_size=WIN_20).over(sym).clip(lower_bound=0.01) - 1)
        .alias("turn_rate_change"),
    )

    # F7. 市值因子: ln(total_mv) (total_mv 单位万元)
    df = df.with_columns(
        pl.col("total_mv").log().alias("ln_total_mv"),
    )

    df = df.drop(["_vol_ret"])
    elapsed = time.time() - t0
    print(f"  [factors] 27 factors in {elapsed:.1f}s")
    return df


TECH_FACTORS = [
    "momentum_20", "momentum_5", "momentum_60",
    "volatility_20", "turnover_mean", "vol_price_div",
    "amplitude_20", "close_ma_bias", "volume_change",
    "upper_shadow", "return_skew",
    "rsi_14", "atr_20", "amihud_20", "downside_vol",
    "gap_ratio", "price_accel", "vol_ratio_5_20", "lower_shadow",
]

FUND_FACTORS = [
    "ep_ttm", "bp", "sp_ttm", "turn_rate_ma20",
    "pe_change_20", "turn_rate_change", "ln_total_mv",
]

ALL_FACTORS = TECH_FACTORS + FUND_FACTORS


# ──────────────────────── Rank 标准化 ────────────────────────
def cross_sectional_rank(df: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    print(f"  [rank] {len(cols)} factors...")
    for col in cols:
        df = df.with_columns(
            (pl.col(col).rank(method="average").over("date")
             / pl.col(col).count().over("date")).alias(f"{col}_rank")
        )
    return df


# ──────────────────────── 标签: 行业中性化 ────────────────────────
def generate_labels(df: pl.DataFrame) -> pl.DataFrame:
    print("  [label] industry-neutral forward returns...")
    df = df.with_columns(
        (pl.col("close").shift(-FORWARD_DAYS).over("ts_code") / pl.col("close") - 1)
        .alias("label_fwd_return"),
    )
    # 行业中性化
    df = df.with_columns(
        (pl.col("label_fwd_return") - pl.col("label_fwd_return").mean().over(["date", "industry"]))
        .alias("label_neutral"),
    )
    valid = df.filter(pl.col("label_neutral").is_not_null())
    print(f"  [label] {len(valid):,}/{len(df):,} valid")
    return df


# ──────────────────────── IC 筛选 ────────────────────────
def compute_rank_ic(df: pl.DataFrame, factor_cols: list[str],
                    label_col: str = "label_neutral") -> dict:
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

    # 打印
    print(f"\n  {'Factor':<26s} {'IC':>7s} {'IC_IR':>7s} {'%Pos':>6s}")
    print("  " + "-" * 50)
    for col, v in sorted(summary.items(), key=lambda x: -abs(x[1]["mean_ic"])):
        tag = "  " if abs(v["mean_ic"]) >= IC_THRESHOLD else "xx"
        print(f"  {tag} {col:<24s} {v['mean_ic']:>+7.4f} {v['ic_ir']:>7.3f} {v['pct_pos']:>5.1%}")

    return summary


def filter_by_ic(ic_summary: dict) -> list[str]:
    kept = [c for c, v in ic_summary.items() if abs(v["mean_ic"]) >= IC_THRESHOLD]
    print(f"\n  [IC] kept {len(kept)}/{len(ic_summary)}")
    return kept


# ──────────────────────── 切分 ────────────────────────
def split(df):
    def _f(d, s, e):
        return d.filter(
            (pl.col("date") >= pl.lit(s).str.to_date("%Y-%m-%d")) &
            (pl.col("date") <= pl.lit(e).str.to_date("%Y-%m-%d"))
        )
    tr = _f(df, TRAIN_START, TRAIN_END)
    va = _f(df, VALID_START, VALID_END)
    te = _f(df, TEST_START, TEST_END)
    for n, d in [("train", tr), ("valid", va), ("test", te)]:
        print(f"  [split] {n:5s}: {len(d):>8,} rows, "
              f"{d['date'].min()} -> {d['date'].max()}")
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

    # --- Regression (Huber) ---
    print("  --- Huber Regression ---")
    ds_t = lgb.Dataset(Xt, label=yt, feature_name=feat_names)
    ds_v = lgb.Dataset(Xv, label=yv, feature_name=feat_names, reference=ds_t)

    p_reg = {
        "objective": "huber", "metric": "mae",
        "learning_rate": 0.05, "num_leaves": 63,
        "min_child_samples": 30, "feature_fraction": 0.75,
        "bagging_fraction": 0.75, "bagging_freq": 3,
        "lambda_l1": 0.01, "lambda_l2": 0.1,
        "max_depth": 7, "verbose": -1, "seed": 42,
    }
    m_reg = lgb.train(p_reg, ds_t, num_boost_round=2000,
                      valid_sets=[ds_t, ds_v], valid_names=["train", "valid"],
                      callbacks=[lgb.log_evaluation(200),
                                 lgb.early_stopping(100, first_metric_only=True)])

    # --- LambdaRank ---
    print("  --- LambdaRank ---")
    def disc(y, groups):
        out = np.zeros_like(y, dtype=np.int32)
        i = 0
        for g in groups:
            r = stats.rankdata(y[i:i+g], method="average") / g * 5
            out[i:i+g] = np.clip(r.astype(np.int32), 0, 4)
            i += g
        return out

    ds_tr = lgb.Dataset(Xt, label=disc(yt, gt), group=gt, feature_name=feat_names)
    ds_vr = lgb.Dataset(Xv, label=disc(yv, gv), group=gv, feature_name=feat_names, reference=ds_tr)

    p_rank = {
        "objective": "lambdarank", "metric": "ndcg", "eval_at": [5, 20],
        "learning_rate": 0.05, "num_leaves": 63,
        "min_child_samples": 30, "feature_fraction": 0.75,
        "bagging_fraction": 0.75, "bagging_freq": 3,
        "lambda_l1": 0.01, "lambda_l2": 0.1,
        "max_depth": 7, "verbose": -1, "seed": 42,
    }
    m_rank = lgb.train(p_rank, ds_tr, num_boost_round=2000,
                       valid_sets=[ds_tr, ds_vr], valid_names=["train", "valid"],
                       callbacks=[lgb.log_evaluation(200),
                                  lgb.early_stopping(100, first_metric_only=True)])

    # 比较
    def eval_ic(pred, y_true, groups):
        ics, i = [], 0
        for g in groups:
            if g >= 20:
                c, _ = stats.spearmanr(pred[i:i+g], y_true[i:i+g])
                if not np.isnan(c):
                    ics.append(c)
            i += g
        return np.mean(ics) if ics else 0.0

    ic_r = eval_ic(m_reg.predict(Xv), yv, gv)
    ic_l = eval_ic(m_rank.predict(Xv), yv, gv)
    print(f"\n  Validation Rank IC:  Regression={ic_r:+.4f}  LambdaRank={ic_l:+.4f}")

    best = (m_reg, "Regression") if ic_r >= ic_l else (m_rank, "LambdaRank")
    print(f"  ** Selected: {best[1]} **")

    best[0].save_model(str(OUTPUT_DIR / "lgbm_best_v4.txt"))

    # Feature importance
    imp = best[0].feature_importance(importance_type="gain")
    print(f"\n  Top features:")
    for n, i in sorted(zip(feat_names, imp), key=lambda x: -x[1])[:15]:
        bar = "#" * int(i / max(imp) * 30)
        print(f"    {n:<26s} {i:>8.0f} {bar}")

    return best


# ──────────────────────── 回测 ────────────────────────
def backtest(test_df, model, feat_cols, top_n=30, freq="monthly"):
    print(f"\n  [bt] top-{top_n}, {freq}")
    tc = test_df.filter(pl.col("label_fwd_return").is_not_null())
    for c in feat_cols:
        tc = tc.filter(pl.col(c).is_not_null())
    if len(tc) == 0:
        print("  No data!"); return None

    scores = model.predict(tc.select(feat_cols).to_numpy().astype(np.float32))
    tc = tc.with_columns(pl.Series("score", scores))

    dates = sorted(tc["date"].unique().to_list())
    if freq == "biweekly":
        rb_dates = [dates[i] for i in range(0, len(dates), 10)]
    else:
        tc2 = tc.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("m"))
        rb_dates = tc2.group_by("m").agg(pl.col("date").min().alias("d")).sort("m")["d"].to_list()

    results = []
    for d in rb_dates:
        day = tc.filter(pl.col("date") == d)
        if len(day) < top_n: continue
        top = day.sort("score", descending=True).head(top_n)
        bot = day.sort("score", descending=True).tail(top_n)
        pr = float(top["label_fwd_return"].mean())
        br = float(day["label_fwd_return"].mean())
        ls = float(top["label_fwd_return"].mean() - bot["label_fwd_return"].mean())
        results.append({"date": str(d), "port": pr, "bench": br,
                        "excess": pr - br, "ls": ls,
                        "top5": top["ts_code"].head(5).to_list()})

    if not results: return None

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
    ann_r = (1 + cum_p) ** (252 / max(len(pr) * FORWARD_DAYS, 1)) - 1
    ann_v = pr.std() * np.sqrt(252 / FORWARD_DAYS)
    sharpe = ann_r / (ann_v + 1e-8)
    ir = ex.mean() / (ex.std() + 1e-8) * np.sqrt(252 / FORWARD_DAYS)

    print(f"\n  {'='*60}")
    print(f"  {freq.upper()} TOP-{top_n} RESULTS  (CSI1000 universe)")
    print(f"  {'='*60}")
    print(f"  Portfolio:  {cum_p:>+8.2%}   Benchmark: {cum_b:>+8.2%}")
    print(f"  Excess:     {cum_p - cum_b:>+8.2%}   Long-Short: {cum_ls:>+8.2%}")
    print(f"  Win rate:   {wr:>8.1%}   Max DD:     {mdd:>8.2%}")
    print(f"  Sharpe:     {sharpe:>8.2f}   Info Ratio: {ir:>8.2f}")
    print(f"  Ann. Ret:   {ann_r:>8.2%}   Ann. Vol:   {ann_v:>8.2%}")
    print(f"  {'='*60}")

    print(f"\n  Date          Port     Bench    Excess   L/S      Top-3")
    print(f"  {'-'*75}")
    for r in results:
        f = "+" if r["excess"] > 0 else " "
        top3 = ",".join(r["top5"][:3])
        print(f"  {r['date']}  {r['port']:>+6.2%}  {r['bench']:>+6.2%}  "
              f"{f}{r['excess']:>+5.2%}  {r['ls']:>+6.2%}  {top3}")

    out = {"config": {"freq": freq, "top_n": top_n, "n_factors": len(feat_cols),
                      "universe": "CSI1000", "industry": "CITIC_L1"},
           "summary": {"cum_port": round(cum_p, 4), "cum_bench": round(cum_b, 4),
                        "excess": round(cum_p - cum_b, 4), "long_short": round(cum_ls, 4),
                        "win_rate": round(float(wr), 4), "sharpe": round(float(sharpe), 4),
                        "max_dd": round(float(mdd), 4), "ir": round(float(ir), 4),
                        "ann_return": round(float(ann_r), 4), "ann_vol": round(float(ann_v), 4)},
           "periods": results}
    with open(OUTPUT_DIR / f"bt_{freq}.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    return out


# ──────────────────────── Main ────────────────────────
def main():
    t0 = time.time()
    print("=" * 64)
    print("  Factor Pipeline v4 (Tushare + CSI1000 + CITIC Industry)")
    print("=" * 64)

    # 1. Build universe & industry
    print("\n[1/8] Build CSI1000 universe")
    universe = build_universe(CSI1000_PATH)

    print("\n[2/8] Build CITIC L1 industry map")
    ind_map = build_industry_map(INDUSTRY_PATH)

    # 2. Load stock data
    print("\n[3/8] Load & forward-adjust stock data")
    df = load_stock_data()

    # 3. Assemble
    print("\n[4/8] Assemble (universe + industry)")
    df = assemble_data(df, universe, ind_map)

    # 4. Factors
    print("\n[5/8] Compute 27 factors (20 tech + 7 fundamental)")
    df = compute_factors(df)

    # 5. Rank
    print("\n[6/8] Cross-sectional rank")
    df = cross_sectional_rank(df, ALL_FACTORS)

    # 6. Labels
    print("\n[7/8] Industry-neutral labels")
    df = generate_labels(df)

    # Save factor table
    factor_path = OUTPUT_DIR / "factor_table_v4.parquet"
    print(f"  [save] writing {factor_path}...")
    df.write_parquet(factor_path)

    # 7. IC screening (train + valid period)
    print("\n[8/8] IC screening + Train + Backtest")
    rank_cols = [f"{c}_rank" for c in ALL_FACTORS]
    ic_df = df.filter(pl.col("date") <= pl.lit(VALID_END).str.to_date("%Y-%m-%d"))
    ic_summary = compute_rank_ic(ic_df, rank_cols, "label_neutral")
    kept = filter_by_ic(ic_summary)

    with open(OUTPUT_DIR / "ic_v4.json", "w") as f:
        json.dump(ic_summary, f, indent=2)

    # 8. Split & Train
    print("\n  --- Split & Train ---")
    tr, va, te = split(df)
    Xt, yt, gt, _ = prepare(tr, kept)
    Xv, yv, gv, _ = prepare(va, kept)
    model, model_name = train_model(Xt, yt, gt, Xv, yv, gv, kept)

    # 9. Backtest
    print("\n  --- Backtest ---")
    backtest(te, model, kept, TOP_N, "monthly")
    print()
    backtest(te, model, kept, TOP_N, "biweekly")

    elapsed = time.time() - t0
    print(f"\n{'='*64}")
    print(f"  v4 done! {elapsed:.0f}s, model={model_name}")
    print(f"  output: {OUTPUT_DIR}")
    print(f"  universe: CSI1000, industry: CITIC L1, factors: {len(kept)}")
    print(f"{'='*64}")


if __name__ == "__main__":
    main()
