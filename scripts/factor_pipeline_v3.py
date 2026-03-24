"""
多因子 LightGBM Pipeline v3 (增强数据版)
========================================
v2 → v3 改进:
  1. 使用增强数据 (PE/PB/PS/换手率/ST标记)
  2. 真实行业分类中性化 (BaoStock 行业代码)
  3. 新增 6 个基本面因子 (PE_rank, PB_rank, 估值变化等)
  4. 过滤 ST 股票
  5. 保留 v2 的模型对比 + IC 筛选框架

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
DATA_DIR = Path("e:/15py/vnpy/research_lab/daily_enhanced")
INDUSTRY_PATH = Path("e:/15py/vnpy/research_lab/industry.parquet")
OUTPUT_DIR = Path("e:/15py/vnpy/research_lab/ml_output_v3")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

WIN_5, WIN_10, WIN_20, WIN_60 = 5, 10, 20, 60
FORWARD_DAYS = 20

TRAIN_START, TRAIN_END = "2023-01-01", "2024-12-31"
VALID_START, VALID_END = "2025-01-01", "2025-09-30"
TEST_START, TEST_END = "2025-10-01", "2026-03-31"

TOP_N = 20
IC_THRESHOLD = 0.01
# =============================================


# ──────────────────────── 加载数据 ────────────────────────
def load_data() -> pl.DataFrame:
    parquet_files = sorted(DATA_DIR.glob("*.parquet"))
    print(f"  [load] {len(parquet_files)} files")

    frames = []
    for f in parquet_files:
        vt_symbol = f.stem
        df = pl.read_parquet(f)
        df = df.with_columns(pl.lit(vt_symbol).alias("symbol"))
        frames.append(df)

    all_df = pl.concat(frames)
    all_df = all_df.with_columns(pl.col("datetime").cast(pl.Date).alias("date"))

    # 过滤停牌 + ST
    before = len(all_df)
    all_df = all_df.filter(
        (pl.col("volume") > 0) & (pl.col("is_st") == 0)
    )
    print(f"  [load] {len(all_df)} rows (removed {before - len(all_df)} halted/ST)")

    # 合并行业
    industry = pl.read_parquet(INDUSTRY_PATH)
    print(f"  [load] {len(industry)} industry records, "
          f"{industry['industry'].n_unique()} industries")

    all_df = all_df.join(industry.select(["symbol", "industry"]), on="symbol", how="left")

    all_df = all_df.sort(["symbol", "date"])
    print(f"  [load] {all_df['date'].min()} -> {all_df['date'].max()}, "
          f"{all_df['symbol'].n_unique()} stocks")

    return all_df


# ──────────────────────── 因子计算 ────────────────────────
def compute_factors(df: pl.DataFrame) -> pl.DataFrame:
    """
    26 个因子:
    - 20 个技术因子 (同 v2)
    - 6 个基本面/估值因子 (新增)
    """
    t0 = time.time()
    print("  [factors] computing...")
    sym = "symbol"

    # === 基础变量 ===
    df = df.with_columns(
        (pl.col("close") / pl.col("close").shift(1).over(sym) - 1).alias("daily_return"),
        (pl.col("volume") / pl.col("volume").shift(1).over(sym) - 1).alias("_vol_ret"),
    )

    # ===== 技术因子 (20个, 同 v2) =====
    df = df.with_columns(
        (pl.col("close") / pl.col("close").shift(WIN_20).over(sym) - 1).alias("momentum_20"),
        (pl.col("close") / pl.col("close").shift(WIN_5).over(sym) - 1).alias("momentum_5"),
        (pl.col("close") / pl.col("close").shift(WIN_60).over(sym) - 1).alias("momentum_60"),
    )
    df = df.with_columns(
        pl.col("daily_return").rolling_std(window_size=WIN_20).over(sym).alias("volatility_20"),
        pl.col("volume").rolling_mean(window_size=WIN_20).over(sym).alias("turnover_mean"),
    )
    df = df.with_columns(
        (-pl.rolling_corr("daily_return", "_vol_ret", window_size=WIN_20).over(sym))
        .alias("vol_price_div"),
    )
    df = df.with_columns(
        ((pl.col("high") - pl.col("low")) / pl.col("close"))
        .rolling_mean(window_size=WIN_20).over(sym).alias("amplitude_20"),
    )
    df = df.with_columns(
        (pl.col("close") / pl.col("close").rolling_mean(window_size=WIN_20).over(sym) - 1)
        .alias("close_ma_bias"),
    )
    df = df.with_columns(
        (pl.col("volume") / pl.col("volume").rolling_mean(window_size=WIN_20).over(sym) - 1)
        .alias("volume_change"),
    )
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

    # Amihud
    df = df.with_columns(
        (pl.col("daily_return").abs() / pl.col("turnover").clip(lower_bound=1.0) * 1e8)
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
        (pl.col("volume").rolling_mean(window_size=WIN_5).over(sym)
         / pl.col("volume").rolling_mean(window_size=WIN_20).over(sym).clip(lower_bound=1.0))
        .alias("vol_ratio_5_20"),
    )

    # 下影线
    df = df.with_columns(
        ((pl.min_horizontal("open", "close") - pl.col("low"))
         / (pl.col("high") - pl.col("low")).clip(lower_bound=1e-8)).alias("lower_shadow"),
    )

    # ===== 基本面/估值因子 (6个, 新增) =====

    # F1. PE 倒数 (EP, earnings yield) - 越高越便宜
    df = df.with_columns(
        pl.when(pl.col("pe_ttm") > 0)
        .then(1.0 / pl.col("pe_ttm"))
        .otherwise(0.0)
        .alias("ep_ttm"),
    )

    # F2. PB 倒数 (BP, book yield)
    df = df.with_columns(
        pl.when(pl.col("pb_mrq") > 0)
        .then(1.0 / pl.col("pb_mrq"))
        .otherwise(0.0)
        .alias("bp_mrq"),
    )

    # F3. 真实换手率 (来自 BaoStock, %)
    # 直接用 turn_rate 列, 取 20 日均值
    df = df.with_columns(
        pl.col("turn_rate").rolling_mean(window_size=WIN_20).over(sym)
        .alias("turn_rate_ma20"),
    )

    # F4. PE 变化率 (估值修复/扩张信号)
    df = df.with_columns(
        pl.when(pl.col("pe_ttm").shift(WIN_20).over(sym) > 0)
        .then(pl.col("pe_ttm") / pl.col("pe_ttm").shift(WIN_20).over(sym) - 1)
        .otherwise(0.0)
        .alias("pe_change_20"),
    )

    # F5. 换手率变化 (活跃度变化)
    df = df.with_columns(
        (pl.col("turn_rate")
         / pl.col("turn_rate").rolling_mean(window_size=WIN_20).over(sym).clip(lower_bound=0.01) - 1)
        .alias("turn_rate_change"),
    )

    # F6. PS 倒数 (SP, sales yield)
    df = df.with_columns(
        pl.when(pl.col("ps_ttm") > 0)
        .then(1.0 / pl.col("ps_ttm"))
        .otherwise(0.0)
        .alias("sp_ttm"),
    )

    df = df.drop(["_vol_ret"])
    elapsed = time.time() - t0
    print(f"  [factors] 26 factors in {elapsed:.1f}s")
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
    "ep_ttm", "bp_mrq", "turn_rate_ma20",
    "pe_change_20", "turn_rate_change", "sp_ttm",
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
        (pl.col("close").shift(-FORWARD_DAYS).over("symbol") / pl.col("close") - 1)
        .alias("label_fwd_return"),
    )
    # 行业中性化
    df = df.with_columns(
        (pl.col("label_fwd_return") - pl.col("label_fwd_return").mean().over(["date", "industry"]))
        .alias("label_neutral"),
    )
    valid = df.filter(pl.col("label_neutral").is_not_null())
    print(f"  [label] {len(valid)}/{len(df)} valid")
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
        print(f"  [split] {n:5s}: {len(d):>7,} rows")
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

    # Regression (Huber)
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
    m_reg = lgb.train(p_reg, ds_t, num_boost_round=1500,
                      valid_sets=[ds_t, ds_v], valid_names=["train", "valid"],
                      callbacks=[lgb.log_evaluation(200),
                                 lgb.early_stopping(80, first_metric_only=True)])

    # LambdaRank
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
    m_rank = lgb.train(p_rank, ds_tr, num_boost_round=1500,
                       valid_sets=[ds_tr, ds_vr], valid_names=["train", "valid"],
                       callbacks=[lgb.log_evaluation(200),
                                  lgb.early_stopping(80, first_metric_only=True)])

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

    best[0].save_model(str(OUTPUT_DIR / "lgbm_best_v3.txt"))

    # Feature importance
    imp = best[0].feature_importance(importance_type="gain")
    print(f"\n  Top features:")
    for n, i in sorted(zip(feat_names, imp), key=lambda x: -x[1])[:12]:
        bar = "#" * int(i / max(imp) * 25)
        print(f"    {n:<26s} {i:>7.0f} {bar}")

    return best


# ──────────────────────── 回测 ────────────────────────
def backtest(test_df, model, feat_cols, top_n=20, freq="biweekly"):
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
                        "top5": top["symbol"].head(5).to_list()})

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

    print(f"\n  {'='*58}")
    print(f"  {freq.upper()} TOP-{top_n} RESULTS")
    print(f"  {'='*58}")
    print(f"  Portfolio:  {cum_p:>+8.2%}   Benchmark: {cum_b:>+8.2%}")
    print(f"  Excess:     {cum_p - cum_b:>+8.2%}   Long-Short: {cum_ls:>+8.2%}")
    print(f"  Win rate:   {wr:>8.1%}   Max DD:     {mdd:>8.2%}")
    print(f"  Sharpe:     {sharpe:>8.2f}   Info Ratio: {ir:>8.2f}")
    print(f"  {'='*58}")

    print(f"\n  Date          Port     Bench    Excess   L/S")
    print(f"  {'-'*52}")
    for r in results:
        f = "+" if r["excess"] > 0 else " "
        print(f"  {r['date']}  {r['port']:>+6.2%}  {r['bench']:>+6.2%}  "
              f"{f}{r['excess']:>+5.2%}  {r['ls']:>+6.2%}")

    out = {"config": {"freq": freq, "top_n": top_n, "n_factors": len(feat_cols)},
           "summary": {"cum_port": round(cum_p, 4), "cum_bench": round(cum_b, 4),
                        "excess": round(cum_p - cum_b, 4), "long_short": round(cum_ls, 4),
                        "win_rate": round(float(wr), 4), "sharpe": round(float(sharpe), 4),
                        "max_dd": round(float(mdd), 4), "ir": round(float(ir), 4)},
           "periods": results}
    with open(OUTPUT_DIR / f"bt_{freq}.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    return out


# ──────────────────────── Main ────────────────────────
def main():
    t0 = time.time()
    print("=" * 60)
    print("  Factor Pipeline v3 (Enhanced Data)")
    print("=" * 60)

    # 1. Load
    print("\n[1/7] Load enhanced data + industry")
    df = load_data()

    # 2. Factors
    print("\n[2/7] Compute 26 factors (20 tech + 6 fundamental)")
    df = compute_factors(df)

    # 3. Rank
    print("\n[3/7] Cross-sectional rank")
    df = cross_sectional_rank(df, ALL_FACTORS)

    # 4. Labels
    print("\n[4/7] Industry-neutral labels")
    df = generate_labels(df)

    # Save factor table
    df.write_parquet(OUTPUT_DIR / "factor_table_v3.parquet")

    # 5. IC screening
    print("\n[5/7] IC screening")
    rank_cols = [f"{c}_rank" for c in ALL_FACTORS]
    ic_df = df.filter(pl.col("date") <= pl.lit(VALID_END).str.to_date("%Y-%m-%d"))
    ic_summary = compute_rank_ic(ic_df, rank_cols, "label_neutral")
    kept = filter_by_ic(ic_summary)

    with open(OUTPUT_DIR / "ic_v3.json", "w") as f:
        json.dump(ic_summary, f, indent=2)

    # 6. Train
    print("\n[6/7] Split & Train")
    tr, va, te = split(df)
    Xt, yt, gt, _ = prepare(tr, kept)
    Xv, yv, gv, _ = prepare(va, kept)
    model, model_name = train_model(Xt, yt, gt, Xv, yv, gv, kept)

    # 7. Backtest
    print("\n[7/7] Backtest")
    backtest(te, model, kept, TOP_N, "biweekly")
    print()
    backtest(te, model, kept, TOP_N, "monthly")

    print(f"\n{'='*60}")
    print(f"  v3 done! {time.time()-t0:.0f}s, model={model_name}")
    print(f"  output: {OUTPUT_DIR}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
