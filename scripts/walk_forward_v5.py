"""
Walk-Forward Cross-Validation for Pipeline v5
==============================================
6 个滚动 Fold:
  Fold 1: 2015-2019 Train → 2020 Test
  Fold 2: 2016-2020 Train → 2021 Test
  Fold 3: 2017-2021 Train → 2022 Test
  Fold 4: 2018-2022 Train → 2023 Test
  Fold 5: 2019-2023 Train → 2024 Test
  Fold 6: 2020-2024 Train → 2025 Test

复用 factor_pipeline_v5.py 的因子框架.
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
DATA_DIR = Path("e:/15py/vnpy/data")
STOCK_PATH = DATA_DIR / "stock_daily.parquet"
CSI1000_PATH = DATA_DIR / "index_daily" / "000852.SH.parquet"
INDUSTRY_PATH = DATA_DIR / "ci_l1_daily.parquet"
REPORT_PATH = DATA_DIR / "report_rc_daily.parquet"
OUTPUT_DIR = Path("e:/15py/vnpy/research_lab/ml_output_wf")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

WIN_5, WIN_10, WIN_20, WIN_60 = 5, 10, 20, 60
FORWARD_DAYS = 20
TTM_LAG = 20
TOP_N = 30
IC_THRESHOLD = 0.01
COST_BPS = 15

# Walk-Forward Folds
FOLDS = [
    {"name": "F1_2020", "train": ("2015-01-01", "2019-12-31"), "test": ("2020-01-01", "2020-12-31")},
    {"name": "F2_2021", "train": ("2016-01-01", "2020-12-31"), "test": ("2021-01-01", "2021-12-31")},
    {"name": "F3_2022", "train": ("2017-01-01", "2021-12-31"), "test": ("2022-01-01", "2022-12-31")},
    {"name": "F4_2023", "train": ("2018-01-01", "2022-12-31"), "test": ("2023-01-01", "2023-12-31")},
    {"name": "F5_2024", "train": ("2019-01-01", "2023-12-31"), "test": ("2024-01-01", "2024-12-31")},
    {"name": "F6_2025", "train": ("2020-01-01", "2024-12-31"), "test": ("2025-01-01", "2025-12-31")},
]
# =============================================


# ──────── 复用 v5 的数据加载和因子逻辑 (精简版) ────────

def build_universe(csi_path):
    idx = pl.read_parquet(csi_path)
    idx = idx.filter(pl.col("con_codes").is_not_null())
    idx = idx.with_columns(pl.col("trade_date").cast(pl.Date).alias("date"))
    universe = idx.select(["date", "con_codes"]).explode("con_codes")
    return universe.rename({"con_codes": "ts_code"})


def build_industry_map(ind_path):
    ind = pl.read_parquet(ind_path, columns=["trade_date", "l1_name", "con_codes"])
    ind = ind.filter(pl.col("con_codes").is_not_null())
    ind = ind.with_columns(pl.col("trade_date").cast(pl.Date).alias("date"))
    ind_map = ind.select(["date", "l1_name", "con_codes"]).explode("con_codes")
    return ind_map.rename({"con_codes": "ts_code", "l1_name": "industry"})


def build_analyst_factors(report_path):
    df = pl.read_parquet(report_path, columns=["report_date", "ts_code", "eps", "rating"])
    df = df.with_columns(pl.col("report_date").cast(pl.Date).alias("rpt_date"))
    df = df.filter(pl.col("ts_code").is_not_null())
    rating_map = {
        "买入": 5.0, "强烈推荐": 5.0, "推荐": 5.0,
        "增持": 4.0, "谨慎推荐": 4.0, "优于大市": 4.0, "跑赢行业": 4.0,
        "中性": 3.0, "持有": 3.0, "同步大市": 3.0,
        "减持": 2.0, "回避": 2.0, "弱于大市": 2.0,
        "卖出": 1.0,
    }
    df = df.with_columns(
        pl.col("rating").replace_strict(rating_map, default=None)
        .cast(pl.Float64).alias("rating_num")
    )
    df = df.with_columns(pl.col("rpt_date").dt.strftime("%Y-%m").alias("month"))
    monthly = df.group_by(["ts_code", "month"]).agg([
        pl.len().alias("report_count"),
        pl.col("eps").drop_nulls().median().alias("consensus_eps"),
        pl.col("rating_num").drop_nulls().mean().alias("avg_rating"),
    ])
    monthly = monthly.sort(["ts_code", "month"])
    monthly = monthly.with_columns(
        pl.col("report_count").rolling_sum(window_size=3).over("ts_code").alias("analyst_coverage_3m"),
        pl.col("consensus_eps").rolling_mean(window_size=3).over("ts_code").alias("consensus_eps_3m"),
        pl.col("avg_rating").rolling_mean(window_size=3).over("ts_code").alias("avg_rating_3m"),
    )
    return monthly.select(["ts_code", "month", "analyst_coverage_3m",
                           "consensus_eps_3m", "avg_rating_3m"])


def load_stock_data():
    df = pl.read_parquet(STOCK_PATH)
    df = df.with_columns(pl.col("trade_date").cast(pl.Date).alias("date"))
    df = df.filter((pl.col("vol") > 0) & (pl.col("is_st") == 0))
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
    df = df.with_columns((pl.col("pct_chg") / 100.0).alias("daily_return"))
    df = df.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("month"))
    return df


def compute_factors(df):
    sym = "ts_code"
    df = df.with_columns(
        (pl.col("vol") / pl.col("vol").shift(1).over(sym) - 1).alias("_vol_ret"),
    )

    # 技术因子
    df = df.with_columns(
        (pl.col("adj_close") / pl.col("adj_close").shift(WIN_20).over(sym) - 1).alias("momentum_20"),
        (pl.col("adj_close") / pl.col("adj_close").shift(WIN_5).over(sym) - 1).alias("momentum_5"),
        (pl.col("adj_close") / pl.col("adj_close").shift(WIN_60).over(sym) - 1).alias("momentum_60"),
    )
    df = df.with_columns(
        pl.col("daily_return").rolling_std(window_size=WIN_20).over(sym).alias("volatility_20"),
        pl.col("vol").rolling_mean(window_size=WIN_20).over(sym).alias("turnover_mean"),
    )
    df = df.with_columns(
        (-pl.rolling_corr("daily_return", "_vol_ret", window_size=WIN_20).over(sym)).alias("vol_price_div"),
    )
    df = df.with_columns(
        ((pl.col("adj_high") - pl.col("adj_low")) / pl.col("adj_close"))
        .rolling_mean(window_size=WIN_20).over(sym).alias("amplitude_20"),
    )
    df = df.with_columns(
        (pl.col("adj_close") / pl.col("adj_close").rolling_mean(window_size=WIN_20).over(sym) - 1)
        .alias("close_ma_bias"),
    )
    df = df.with_columns(
        (pl.col("vol") / pl.col("vol").rolling_mean(window_size=WIN_20).over(sym) - 1).alias("volume_change"),
    )
    df = df.with_columns(
        ((pl.col("adj_high") - pl.max_horizontal("adj_open", "adj_close"))
         / (pl.col("adj_high") - pl.col("adj_low")).clip(lower_bound=1e-8)).alias("upper_shadow"),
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
    df = df.with_columns(pl.col("adj_close").shift(1).over(sym).alias("_pc"))
    df = df.with_columns(
        pl.max_horizontal(
            pl.col("adj_high") - pl.col("adj_low"),
            (pl.col("adj_high") - pl.col("_pc")).abs(),
            (pl.col("adj_low") - pl.col("_pc")).abs(),
        ).alias("_tr"),
    )
    df = df.with_columns(
        (pl.col("_tr").rolling_mean(window_size=WIN_20).over(sym) / pl.col("adj_close")).alias("atr_20"),
    )
    df = df.drop(["_pc", "_tr"])
    # Amihud
    df = df.with_columns(
        (pl.col("daily_return").abs() / pl.col("amount").clip(lower_bound=1.0) * 1e6)
        .rolling_mean(window_size=WIN_20).over(sym).alias("amihud_20"),
    )
    # 下行波动
    df = df.with_columns(
        pl.col("daily_return").clip(upper_bound=0).pow(2)
        .rolling_mean(window_size=WIN_20).over(sym).sqrt().alias("downside_vol"),
    )
    # 跳空
    df = df.with_columns(
        (pl.col("adj_open") / pl.col("adj_close").shift(1).over(sym) - 1).alias("gap_ratio"),
    )
    # 加速度
    df = df.with_columns(
        (pl.col("momentum_5") - pl.col("momentum_5").shift(WIN_5).over(sym)).alias("price_accel"),
    )
    # 量比
    df = df.with_columns(
        (pl.col("vol").rolling_mean(window_size=WIN_5).over(sym)
         / pl.col("vol").rolling_mean(window_size=WIN_20).over(sym).clip(lower_bound=1.0))
        .alias("vol_ratio_5_20"),
    )
    # 下影线
    df = df.with_columns(
        ((pl.min_horizontal("adj_open", "adj_close") - pl.col("adj_low"))
         / (pl.col("adj_high") - pl.col("adj_low")).clip(lower_bound=1e-8)).alias("lower_shadow"),
    )
    # 波动率调整动量
    df = df.with_columns(
        (pl.col("momentum_20") / pl.col("volatility_20").clip(lower_bound=1e-8)).alias("risk_adj_mom_20"),
    )

    # 基本面因子 (TTM滞后)
    df = df.with_columns(
        pl.when(pl.col("pe_ttm").shift(TTM_LAG).over(sym) > 0)
        .then(1.0 / pl.col("pe_ttm").shift(TTM_LAG).over(sym)).otherwise(0.0).alias("ep_ttm"),
    )
    df = df.with_columns(
        pl.when(pl.col("pb").shift(TTM_LAG).over(sym) > 0)
        .then(1.0 / pl.col("pb").shift(TTM_LAG).over(sym)).otherwise(0.0).alias("bp"),
    )
    df = df.with_columns(
        pl.when(pl.col("ps_ttm").shift(TTM_LAG).over(sym) > 0)
        .then(1.0 / pl.col("ps_ttm").shift(TTM_LAG).over(sym)).otherwise(0.0).alias("sp_ttm"),
    )
    df = df.with_columns(
        pl.col("turnover_rate_f").rolling_mean(window_size=WIN_20).over(sym).alias("turn_rate_ma20"),
    )
    df = df.with_columns(
        pl.when(pl.col("pe_ttm").shift(WIN_20 + TTM_LAG).over(sym) > 0)
        .then(pl.col("pe_ttm").shift(TTM_LAG).over(sym)
              / pl.col("pe_ttm").shift(WIN_20 + TTM_LAG).over(sym) - 1)
        .otherwise(0.0).alias("pe_change_20"),
    )
    df = df.with_columns(
        (pl.col("turnover_rate_f")
         / pl.col("turnover_rate_f").rolling_mean(window_size=WIN_20).over(sym).clip(lower_bound=0.01) - 1)
        .alias("turn_rate_change"),
    )
    df = df.with_columns(pl.col("total_mv").log().alias("ln_total_mv"))

    df = df.drop(["_vol_ret"])
    return df


TECH_FACTORS = [
    "momentum_20", "momentum_5", "momentum_60",
    "volatility_20", "turnover_mean", "vol_price_div",
    "amplitude_20", "close_ma_bias", "volume_change",
    "upper_shadow", "return_skew",
    "rsi_14", "atr_20", "amihud_20", "downside_vol",
    "gap_ratio", "price_accel", "vol_ratio_5_20", "lower_shadow",
    "risk_adj_mom_20",
]
FUND_FACTORS = [
    "ep_ttm", "bp", "sp_ttm", "turn_rate_ma20",
    "pe_change_20", "turn_rate_change", "ln_total_mv",
]
ANALYST_FACTORS = ["analyst_coverage_3m", "consensus_eps_3m", "avg_rating_3m"]


def add_value_pca(df):
    value_cols = ["ep_ttm", "bp", "sp_ttm"]
    vals = df.select(value_cols).fill_null(0.0).to_numpy().astype(np.float32)
    mean = np.nanmean(vals, axis=0)
    std = np.nanstd(vals, axis=0) + 1e-8
    vals_z = (vals - mean) / std
    pca = PCA(n_components=1)
    score = pca.fit_transform(vals_z).flatten()
    return df.with_columns(pl.Series("value_score", score))


def cross_sectional_rank(df, cols):
    for col in cols:
        df = df.with_columns(
            (pl.col(col).rank(method="average").over("date")
             / pl.col(col).count().over("date")).alias(f"{col}_rank")
        )
    return df


def generate_labels(df):
    sym = "ts_code"
    df = df.with_columns((1 + pl.col("daily_return")).log().alias("_log_ret"))
    df = df.with_columns(pl.col("_log_ret").cum_sum().over(sym).alias("_cum"))
    df = df.with_columns(
        (pl.col("_cum").shift(-FORWARD_DAYS).over(sym) - pl.col("_cum")).alias("_fwd_log")
    )
    df = df.with_columns((pl.col("_fwd_log").exp() - 1).alias("label_fwd_return"))
    df = df.drop(["_log_ret", "_cum", "_fwd_log"])
    df = df.with_columns(
        (pl.col("label_fwd_return") - pl.col("label_fwd_return").mean().over(["date", "industry"]))
        .alias("label_neutral"),
    )
    return df


# ──────── Walk-Forward 核心 ────────

def date_filter(df, start, end):
    return df.filter(
        (pl.col("date") >= pl.lit(start).str.to_date("%Y-%m-%d")) &
        (pl.col("date") <= pl.lit(end).str.to_date("%Y-%m-%d"))
    )


def prepare(df, feat_cols, label="label_neutral"):
    d = df.filter(pl.col(label).is_not_null())
    for c in feat_cols:
        d = d.filter(pl.col(c).is_not_null())
    X = d.select(feat_cols).to_numpy().astype(np.float32)
    y = d[label].to_numpy().astype(np.float32)
    g = d.group_by("date", maintain_order=True).len()["len"].to_numpy()
    return X, y, g, d


def train_fold(Xt, yt, gt, feat_names):
    """快速训练 Huber 回归 (跳过 LambdaRank 对比, 省时间)"""
    ds_t = lgb.Dataset(Xt, label=yt, feature_name=feat_names)
    params = {
        "objective": "huber", "metric": "mae",
        "learning_rate": 0.05, "num_leaves": 63,
        "min_child_samples": 30, "feature_fraction": 0.75,
        "bagging_fraction": 0.75, "bagging_freq": 3,
        "lambda_l1": 0.01, "lambda_l2": 0.1,
        "max_depth": 7, "verbose": -1, "seed": 42,
    }
    model = lgb.train(params, ds_t, num_boost_round=500,
                      callbacks=[lgb.log_evaluation(0)])
    return model


def backtest_fold(test_df, model, feat_cols, top_n, freq="monthly"):
    tc = test_df.filter(pl.col("label_fwd_return").is_not_null())
    for c in feat_cols:
        tc = tc.filter(pl.col(c).is_not_null())
    if len(tc) == 0:
        return []

    scores = model.predict(tc.select(feat_cols).to_numpy().astype(np.float32))
    tc = tc.with_columns(pl.Series("score", scores))

    dates = sorted(tc["date"].unique().to_list())
    if freq == "biweekly":
        rb_dates = [dates[i] for i in range(0, len(dates), 10)]
    else:
        tc2 = tc.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("m"))
        rb_dates = tc2.group_by("m").agg(pl.col("date").min().alias("d")).sort("m")["d"].to_list()

    results = []
    prev_holdings = set()
    for d in rb_dates:
        day = tc.filter(pl.col("date") == d)
        if len(day) < top_n:
            continue
        top = day.sort("score", descending=True).head(top_n)
        bot = day.sort("score", descending=True).tail(top_n)
        cur_holdings = set(top["ts_code"].to_list())
        turnover = len(cur_holdings - prev_holdings) / top_n if prev_holdings else 1.0
        cost = turnover * COST_BPS * 2 / 10000
        pr = float(top["label_fwd_return"].mean()) - cost
        br = float(day["label_fwd_return"].mean())
        ls = float(top["label_fwd_return"].mean() - bot["label_fwd_return"].mean())
        results.append({"date": str(d), "port": pr, "bench": br,
                        "excess": pr - br, "ls": ls})
        prev_holdings = cur_holdings
    return results


def summarize(results, label=""):
    if not results:
        print(f"  [{label}] No results!")
        return {}
    pr = np.array([r["port"] for r in results])
    br = np.array([r["bench"] for r in results])
    ex = np.array([r["excess"] for r in results])
    ls = np.array([r["ls"] for r in results])
    cum_p = np.prod(1 + pr) - 1
    cum_b = np.prod(1 + br) - 1
    wr = (ex > 0).mean()
    nav = np.cumprod(1 + pr)
    mdd = (1 - nav / np.maximum.accumulate(nav)).max()
    ann_r = (1 + cum_p) ** (252 / max(len(pr) * FORWARD_DAYS, 1)) - 1
    ann_v = pr.std() * np.sqrt(252 / FORWARD_DAYS) if len(pr) > 1 else 0
    sharpe = ann_r / (ann_v + 1e-8)
    return {
        "label": label, "n_periods": len(pr),
        "cum_port": round(cum_p, 4), "cum_bench": round(cum_b, 4),
        "excess": round(cum_p - cum_b, 4),
        "win_rate": round(float(wr), 4),
        "sharpe": round(float(sharpe), 2),
        "max_dd": round(float(mdd), 4),
        "ann_return": round(float(ann_r), 4),
    }


# ──────── Main ────────

def main():
    t0 = time.time()
    print("=" * 68)
    print("  Walk-Forward Cross-Validation (6 Folds)")
    print("  Based on Pipeline v5 factor framework")
    print("=" * 68)

    # 1. Load data (one-time)
    print("\n[PREP] Loading data...")
    universe = build_universe(CSI1000_PATH)
    ind_map = build_industry_map(INDUSTRY_PATH)
    analyst = build_analyst_factors(REPORT_PATH)
    print("  Loading stock data...")
    df = load_stock_data()

    # Assemble
    print("  Assembling...")
    before = df["ts_code"].n_unique()
    df = df.join(universe, on=["date", "ts_code"], how="inner")
    print(f"  {before} -> {df['ts_code'].n_unique()} stocks (CSI1000)")
    df = df.join(ind_map.select(["date", "ts_code", "industry"]),
                 on=["date", "ts_code"], how="left")
    df = df.with_columns(pl.col("industry").fill_null("Unknown"))
    df = df.join(analyst, on=["ts_code", "month"], how="left")
    df = df.with_columns(
        pl.col("analyst_coverage_3m").fill_null(0.0),
        pl.col("consensus_eps_3m").fill_null(0.0),
        pl.col("avg_rating_3m").fill_null(0.0),
    )

    # Factors
    print("  Computing factors...")
    df = compute_factors(df)
    df = add_value_pca(df)

    # Factor list (PCA replaces EP/SP/BP)
    all_factors = [f for f in TECH_FACTORS + FUND_FACTORS + ANALYST_FACTORS
                   if f not in ("ep_ttm", "bp", "sp_ttm")]
    all_factors.append("value_score")

    # Rank + Labels
    print("  Ranking & labeling...")
    df = cross_sectional_rank(df, all_factors)
    df = generate_labels(df)

    rank_cols = [f"{c}_rank" for c in all_factors]

    prep_time = time.time() - t0
    print(f"\n[PREP] Done in {prep_time:.0f}s. Starting Walk-Forward...\n")

    # 2. Walk-Forward Loop
    all_monthly_results = []
    all_biweekly_results = []
    fold_summaries = []
    fold_importances = {}

    for i, fold in enumerate(FOLDS):
        ft0 = time.time()
        name = fold["name"]
        tr_s, tr_e = fold["train"]
        te_s, te_e = fold["test"]

        print(f"{'='*60}")
        print(f"  Fold {i+1}/6: {name}")
        print(f"  Train: {tr_s} -> {tr_e}  |  Test: {te_s} -> {te_e}")
        print(f"{'='*60}")

        # Split
        train_df = date_filter(df, tr_s, tr_e)
        test_df = date_filter(df, te_s, te_e)
        print(f"  Train: {len(train_df):,} rows, Test: {len(test_df):,} rows")

        if len(train_df) == 0 or len(test_df) == 0:
            print(f"  SKIP: insufficient data")
            continue

        # IC screening on train set
        ic_valid = train_df.filter(pl.col("label_neutral").is_not_null())
        for c in rank_cols:
            ic_valid = ic_valid.filter(pl.col(c).is_not_null())

        dates = sorted(ic_valid["date"].unique().to_list())
        ic_results = {col: [] for col in rank_cols}
        for d in dates[::5]:  # sample every 5th date for speed
            day_df = ic_valid.filter(pl.col("date") == d)
            if len(day_df) < 30:
                continue
            label_arr = day_df["label_neutral"].to_numpy()
            for col in rank_cols:
                corr, _ = stats.spearmanr(day_df[col].to_numpy(), label_arr)
                if not np.isnan(corr):
                    ic_results[col].append(corr)

        kept = []
        for col in rank_cols:
            ics = np.array(ic_results[col])
            if len(ics) > 0 and abs(ics.mean()) >= IC_THRESHOLD:
                kept.append(col)
        print(f"  IC kept: {len(kept)}/{len(rank_cols)} factors")

        if len(kept) < 5:
            print(f"  SKIP: too few factors")
            continue

        # Train
        Xt, yt, gt, _ = prepare(train_df, kept)
        print(f"  Training on {Xt.shape}...")
        model = train_fold(Xt, yt, gt, kept)

        # Feature importance
        imp = model.feature_importance(importance_type="gain")
        imp_dict = {n: int(v) for n, v in zip(kept, imp)}
        fold_importances[name] = imp_dict
        top3 = sorted(imp_dict.items(), key=lambda x: -x[1])[:3]
        print(f"  Top-3: {', '.join(f'{n}({v})' for n,v in top3)}")

        # Backtest
        m_results = backtest_fold(test_df, model, kept, TOP_N, "monthly")
        b_results = backtest_fold(test_df, model, kept, TOP_N, "biweekly")

        m_sum = summarize(m_results, f"{name}_monthly")
        b_sum = summarize(b_results, f"{name}_biweekly")

        fold_summaries.append({"fold": name, "monthly": m_sum, "biweekly": b_sum})
        all_monthly_results.extend(m_results)
        all_biweekly_results.extend(b_results)

        print(f"  Monthly:  port={m_sum.get('cum_port',0):+.2%}, "
              f"excess={m_sum.get('excess',0):+.2%}, "
              f"sharpe={m_sum.get('sharpe',0):.2f}, "
              f"wr={m_sum.get('win_rate',0):.0%}")
        print(f"  Biweekly: port={b_sum.get('cum_port',0):+.2%}, "
              f"excess={b_sum.get('excess',0):+.2%}, "
              f"sharpe={b_sum.get('sharpe',0):.2f}")
        print(f"  ({time.time()-ft0:.0f}s)\n")

    # 3. Aggregate Results
    print("\n" + "=" * 68)
    print("  WALK-FORWARD AGGREGATE RESULTS (6 Folds, 2020-2025)")
    print("=" * 68)

    # Monthly aggregate
    m_agg = summarize(all_monthly_results, "ALL_monthly")
    b_agg = summarize(all_biweekly_results, "ALL_biweekly")

    print(f"\n  {'Fold':<15s} {'Port':>8s} {'Bench':>8s} {'Excess':>8s} {'Sharpe':>7s} {'WR':>6s} {'MDD':>7s}")
    print(f"  {'-'*60}")
    for fs in fold_summaries:
        m = fs["monthly"]
        print(f"  {fs['fold']:<15s} {m.get('cum_port',0):>+7.2%} "
              f"{m.get('cum_bench',0):>+7.2%} "
              f"{m.get('excess',0):>+7.2%} "
              f"{m.get('sharpe',0):>7.2f} "
              f"{m.get('win_rate',0):>5.0%} "
              f"{m.get('max_dd',0):>7.2%}")
    print(f"  {'-'*60}")
    print(f"  {'TOTAL':<15s} {m_agg.get('cum_port',0):>+7.2%} "
          f"{m_agg.get('cum_bench',0):>+7.2%} "
          f"{m_agg.get('excess',0):>+7.2%} "
          f"{m_agg.get('sharpe',0):>7.2f} "
          f"{m_agg.get('win_rate',0):>5.0%} "
          f"{m_agg.get('max_dd',0):>7.2%}")

    # Biweekly
    print(f"\n  {'Fold':<15s} {'Port':>8s} {'Excess':>8s} {'Sharpe':>7s} {'L/S':>8s}")
    print(f"  {'-'*45}")
    for fs in fold_summaries:
        b = fs["biweekly"]
        ls_sum = sum(r["ls"] for r in all_biweekly_results
                     if r["date"].startswith(fs["fold"][-4:]))
        print(f"  {fs['fold']:<15s} {b.get('cum_port',0):>+7.2%} "
              f"{b.get('excess',0):>+7.2%} "
              f"{b.get('sharpe',0):>7.2f}")
    print(f"  {'-'*45}")
    print(f"  {'TOTAL':<15s} {b_agg.get('cum_port',0):>+7.2%} "
          f"{b_agg.get('excess',0):>+7.2%} "
          f"{b_agg.get('sharpe',0):>7.2f}")

    # Feature stability
    print(f"\n  Factor Importance Stability (Top-5 per fold):")
    print(f"  {'-'*60}")
    from collections import Counter
    all_top5 = Counter()
    for name, imp in fold_importances.items():
        top5 = [n for n, _ in sorted(imp.items(), key=lambda x: -x[1])[:5]]
        all_top5.update(top5)
        print(f"  {name}: {', '.join(top5)}")
    print(f"\n  Most stable factors (appeared in Top-5 across folds):")
    for factor, count in all_top5.most_common(8):
        bar = "█" * count
        print(f"    {factor:<30s} {count}/6 {bar}")

    # Win rate breakdown
    pos_excess_folds = sum(1 for fs in fold_summaries
                          if fs["monthly"].get("excess", 0) > 0)
    print(f"\n  Fold Win Rate: {pos_excess_folds}/{len(fold_summaries)} "
          f"folds with positive monthly excess")

    # Save
    output = {
        "folds": fold_summaries,
        "monthly_aggregate": m_agg,
        "biweekly_aggregate": b_agg,
        "all_monthly_periods": all_monthly_results,
        "all_biweekly_periods": all_biweekly_results,
        "feature_importance": fold_importances,
    }
    with open(OUTPUT_DIR / "walk_forward_results.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    elapsed = time.time() - t0
    print(f"\n{'='*68}")
    print(f"  Walk-Forward done! {elapsed:.0f}s")
    print(f"  6-year monthly excess: {m_agg.get('excess',0):+.2%}")
    print(f"  6-year monthly Sharpe: {m_agg.get('sharpe',0):.2f}")
    print(f"  output: {OUTPUT_DIR}")
    print(f"{'='*68}")


if __name__ == "__main__":
    main()
