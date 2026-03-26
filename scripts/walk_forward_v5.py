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
import warnings
import json
import time
import sys

warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

try:
    import factor_pipeline_v5 as v5
except ModuleNotFoundError:
    from scripts import factor_pipeline_v5 as v5

# ====================== 配置 ======================
DATA_DIR = v5.DATA_DIR
STOCK_PATH = v5.STOCK_PATH
CSI1000_PATH = v5.CSI1000_PATH
INDUSTRY_PATH = v5.INDUSTRY_PATH
REPORT_PATH = v5.REPORT_PATH
OUTPUT_DIR = ROOT_DIR / "research_lab" / "ml_output_wf"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

WIN_5, WIN_10, WIN_20, WIN_60 = v5.WIN_5, v5.WIN_10, v5.WIN_20, v5.WIN_60
FORWARD_DAYS = v5.FORWARD_DAYS
TTM_LAG = v5.TTM_LAG
TOP_N = v5.TOP_N
IC_THRESHOLD = v5.IC_THRESHOLD
COST_BPS = v5.COST_BPS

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
build_universe = v5.build_universe
build_industry_map = v5.build_industry_map
build_analyst_factors = v5.build_analyst_factors
load_stock_data = v5.load_stock_data
compute_factors = v5.compute_factors
add_value_pca = v5.add_value_pca
cross_sectional_rank = v5.cross_sectional_rank
compute_forward_returns = v5.compute_forward_returns
generate_labels = v5.generate_labels

TECH_FACTORS = v5.TECH_FACTORS
FUND_FACTORS = v5.FUND_FACTORS
ANALYST_FACTORS = v5.ANALYST_FACTORS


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
    return_col, holding_days = v5.get_backtest_return_config(freq)
    tc = test_df.filter(pl.col(return_col).is_not_null())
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
        pr = float(top[return_col].mean()) - cost
        br = float(day[return_col].mean())
        ls = float(top[return_col].mean() - bot[return_col].mean())
        results.append({"date": str(d), "port": pr, "bench": br,
                        "excess": pr - br, "ls": ls,
                        "holding_days": holding_days, "return_col": return_col})
        prev_holdings = cur_holdings
    return results


def summarize(results, label="", freq="monthly"):
    if not results:
        print(f"  [{label}] No results!")
        return {}
    _, holding_days = v5.get_backtest_return_config(freq)
    pr = np.array([r["port"] for r in results])
    br = np.array([r["bench"] for r in results])
    ex = np.array([r["excess"] for r in results])
    ls = np.array([r["ls"] for r in results])
    cum_p = np.prod(1 + pr) - 1
    cum_b = np.prod(1 + br) - 1
    wr = (ex > 0).mean()
    nav = np.cumprod(1 + pr)
    mdd = (1 - nav / np.maximum.accumulate(nav)).max()
    ann_r = (1 + cum_p) ** (252 / max(len(pr) * holding_days, 1)) - 1
    ann_v = pr.std() * np.sqrt(252 / holding_days) if len(pr) > 1 else 0
    sharpe = ann_r / (ann_v + 1e-8)
    return {
        "label": label, "n_periods": len(pr),
        "cum_port": round(cum_p, 4), "cum_bench": round(cum_b, 4),
        "excess": round(cum_p - cum_b, 4),
        "win_rate": round(float(wr), 4),
        "sharpe": round(float(sharpe), 2),
        "max_dd": round(float(mdd), 4),
        "ann_return": round(float(ann_r), 4),
        "holding_days": holding_days,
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

    print("  Attaching analyst report-day aggregates...")
    df = df.join(analyst, on=["ts_code", "date"], how="left")

    # Factors on ALL stocks
    print("  Computing factors on ALL stocks...")
    df = compute_factors(df)
    df = add_value_pca(df)
    df = compute_forward_returns(df)

    # Assemble after factor/label windows are computed
    print("  Assembling CSI1000 universe...")
    df = v5.assemble_data(df, universe, ind_map)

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

        m_sum = summarize(m_results, f"{name}_monthly", "monthly")
        b_sum = summarize(b_results, f"{name}_biweekly", "biweekly")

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
    m_agg = summarize(all_monthly_results, "ALL_monthly", "monthly")
    b_agg = summarize(all_biweekly_results, "ALL_biweekly", "biweekly")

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
    print(f"\n  {'Fold':<15s} {'Port':>8s} {'Excess':>8s} {'Sharpe':>7s}")
    print(f"  {'-'*45}")
    for fs in fold_summaries:
        b = fs["biweekly"]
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
