"""
多因子机器学习策略 Pipeline
=========================
1. 读取 Parquet 日线数据 (中证500成分股)
2. 计算 10 个 alpha 因子
3. 生成训练标签 (未来 20 日收益率)
4. 时间序列切分 (Train / Valid / Test)
5. LightGBM 排序模型训练
6. 月频等权 Top-20 回测

依赖: polars, lightgbm, numpy, matplotlib
"""

import polars as pl
import numpy as np
import lightgbm as lgb
from pathlib import Path
from datetime import datetime
import warnings
import json

warnings.filterwarnings("ignore")

# ====================== 配置 ======================
DATA_DIR = Path("e:/15py/vnpy/research_lab/daily")
OUTPUT_DIR = Path("e:/15py/vnpy/research_lab/ml_output")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 因子计算参数
MOMENTUM_LONG = 20       # 长期动量窗口
MOMENTUM_SHORT = 5       # 短期动量窗口
VOLATILITY_WINDOW = 20   # 波动率窗口
TURNOVER_WINDOW = 20     # 换手率均值窗口
MA_WINDOW = 20           # 均线窗口
AMPLITUDE_WINDOW = 20    # 振幅窗口

# 标签参数
FORWARD_DAYS = 20        # 未来收益率天数

# 时间切分 (按你的要求)
TRAIN_START = "2023-01-01"
TRAIN_END   = "2024-12-31"
VALID_START = "2025-01-01"
VALID_END   = "2025-09-30"
TEST_START  = "2025-10-01"
TEST_END    = "2026-03-31"

# 回测参数
TOP_N = 20               # 持仓数量
# =============================================


def load_all_stocks(data_dir: Path) -> pl.DataFrame:
    """读取所有 Parquet 文件，合并为一个大表"""
    parquet_files = sorted(data_dir.glob("*.parquet"))
    print(f"📂 找到 {len(parquet_files)} 个 Parquet 文件")

    frames = []
    for f in parquet_files:
        vt_symbol = f.stem  # e.g. "000009.SZSE"
        df = pl.read_parquet(f)
        df = df.with_columns(pl.lit(vt_symbol).alias("symbol"))
        frames.append(df)

    all_df = pl.concat(frames)

    # 转为日期列（去掉时间部分便于后续 join）
    all_df = all_df.with_columns(
        pl.col("datetime").cast(pl.Date).alias("date")
    )

    # 过滤停牌日 (volume=0 的行)
    before = len(all_df)
    all_df = all_df.filter(pl.col("volume") > 0)
    after = len(all_df)
    print(f"   过滤停牌日: {before} → {after} 行 (移除 {before - after} 行)")

    # 排序
    all_df = all_df.sort(["symbol", "date"])
    print(f"   日期范围: {all_df['date'].min()} → {all_df['date'].max()}")
    print(f"   股票数: {all_df['symbol'].n_unique()}")

    return all_df


def compute_factors(df: pl.DataFrame) -> pl.DataFrame:
    """
    在每只股票内部计算 10 个因子 (over partition by symbol)

    因子列表:
    1. momentum_20   - 20 日动量 (收益率)
    2. momentum_5    - 5 日动量
    3. volatility_20 - 20 日收益率波动率
    4. turnover_mean - 20 日换手率均值 (用 turnover/volume 近似, 或直接用 volume 均值)
    5. vol_price_div - 量价背离 (价格变化与成交量变化方向相反的度量)
    6. amplitude_20  - 20 日振幅均值
    7. close_ma_bias - 收盘价 / 20 日均线偏离度
    8. volume_change - 成交量变化率 (当日 vs 20 日均量)
    9. upper_shadow  - 上影线比例
    10. return_skew   - 20 日涨跌幅偏度
    """
    print("\n🔧 开始计算 10 个因子...")

    # 先计算日收益率 (每只股票单独)
    df = df.with_columns(
        (pl.col("close") / pl.col("close").shift(1).over("symbol") - 1)
        .alias("daily_return")
    )

    # ---- 因子 1: 20 日动量 ----
    df = df.with_columns(
        (pl.col("close") / pl.col("close").shift(MOMENTUM_LONG).over("symbol") - 1)
        .alias("momentum_20")
    )

    # ---- 因子 2: 5 日动量 ----
    df = df.with_columns(
        (pl.col("close") / pl.col("close").shift(MOMENTUM_SHORT).over("symbol") - 1)
        .alias("momentum_5")
    )

    # ---- 因子 3: 20 日波动率 ----
    df = df.with_columns(
        pl.col("daily_return")
        .rolling_std(window_size=VOLATILITY_WINDOW)
        .over("symbol")
        .alias("volatility_20")
    )

    # ---- 因子 4: 换手率均值 (用成交额 / 收盘价 近似流通市值) ----
    # 因为没有真实换手率数据，用 volume 的 20 日均值作为流动性代理
    df = df.with_columns(
        pl.col("volume")
        .rolling_mean(window_size=TURNOVER_WINDOW)
        .over("symbol")
        .alias("turnover_mean")
    )

    # ---- 因子 5: 量价背离 ----
    # 定义: 过去 20 日 (价格变化 * 成交量变化) 的相关性取负
    # 负值 → 量价背离 (价涨量缩 或 价跌量增)
    df = df.with_columns(
        (pl.col("volume") / pl.col("volume").shift(1).over("symbol") - 1)
        .alias("volume_return")
    )
    df = df.with_columns(
        pl.rolling_corr(
            pl.col("daily_return"),
            pl.col("volume_return"),
            window_size=VOLATILITY_WINDOW,
        )
        .over("symbol")
        .alias("vol_price_div")
    )
    # 量价背离 → 取负 (背离程度越大值越大)
    df = df.with_columns(
        (-pl.col("vol_price_div")).alias("vol_price_div")
    )

    # ---- 因子 6: 20 日振幅均值 ----
    df = df.with_columns(
        ((pl.col("high") - pl.col("low")) / pl.col("close"))
        .rolling_mean(window_size=AMPLITUDE_WINDOW)
        .over("symbol")
        .alias("amplitude_20")
    )

    # ---- 因子 7: 收盘价/20日均线偏离度 ----
    df = df.with_columns(
        (pl.col("close") / pl.col("close").rolling_mean(window_size=MA_WINDOW).over("symbol") - 1)
        .alias("close_ma_bias")
    )

    # ---- 因子 8: 成交量变化率 (当日 vs 20 日均量) ----
    df = df.with_columns(
        (pl.col("volume") / pl.col("volume").rolling_mean(window_size=VOLATILITY_WINDOW).over("symbol") - 1)
        .alias("volume_change")
    )

    # ---- 因子 9: 上影线比例 ----
    # (high - max(open, close)) / (high - low)
    df = df.with_columns(
        (
            (pl.col("high") - pl.max_horizontal("open", "close"))
            / (pl.col("high") - pl.col("low")).clip(lower_bound=1e-8)
        ).alias("upper_shadow")
    )

    # ---- 因子 10: 20 日涨跌幅偏度 ----
    # Polars 没有 rolling_skew，手动实现
    # skewness = E[(x-μ)^3] / σ^3
    # 用 rolling 的方式: 先算 rolling_mean 和 rolling_std，再算三阶矩
    df = df.with_columns(
        pl.col("daily_return")
        .rolling_mean(window_size=VOLATILITY_WINDOW)
        .over("symbol")
        .alias("_ret_mean"),
        pl.col("daily_return")
        .rolling_std(window_size=VOLATILITY_WINDOW)
        .over("symbol")
        .alias("_ret_std"),
    )
    df = df.with_columns(
        ((pl.col("daily_return") - pl.col("_ret_mean")) / pl.col("_ret_std").clip(lower_bound=1e-8))
        .pow(3)
        .rolling_mean(window_size=VOLATILITY_WINDOW)
        .over("symbol")
        .alias("return_skew")
    )

    # 清理临时列
    df = df.drop(["_ret_mean", "_ret_std", "volume_return"])

    print("   ✅ 10 个因子计算完成")
    return df


FACTOR_COLS = [
    "momentum_20", "momentum_5", "volatility_20", "turnover_mean",
    "vol_price_div", "amplitude_20", "close_ma_bias", "volume_change",
    "upper_shadow", "return_skew",
]


def generate_labels(df: pl.DataFrame) -> pl.DataFrame:
    """生成标签: 未来 20 日收益率"""
    print("\n🏷️  生成标签 (未来 20 日收益率)...")

    df = df.with_columns(
        (pl.col("close").shift(-FORWARD_DAYS).over("symbol") / pl.col("close") - 1)
        .alias("label_fwd_return")
    )

    # 统计
    valid_labels = df.filter(pl.col("label_fwd_return").is_not_null())
    print(f"   有效标签数: {len(valid_labels)} / {len(df)}")

    return df


def cross_sectional_rank_normalize(df: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    """
    截面标准化: 每个交易日内, 对因子做 rank 再除以当日股票数 → [0, 1]
    这对 LightGBM 排序模型非常关键
    """
    print("\n📊 截面 Rank 标准化...")

    for col in cols:
        rank_col = f"{col}_rank"
        df = df.with_columns(
            pl.col(col)
            .rank(method="average")
            .over("date")
            .alias(rank_col)
        )
        # 归一化到 [0, 1]
        df = df.with_columns(
            (pl.col(rank_col) / pl.col(rank_col).max().over("date"))
            .alias(rank_col)
        )

    print(f"   ✅ {len(cols)} 个因子已 Rank 标准化")
    return df


def split_dataset(df: pl.DataFrame):
    """
    时间序列切分:
    - 训练集: 2023-01-01 ~ 2024-12-31
    - 验证集: 2025-01-01 ~ 2025-09-30
    - 测试集: 2025-10-01 ~ 2026-03-31
    """
    print("\n✂️  时间序列切分...")

    train = df.filter(
        (pl.col("date") >= pl.lit(TRAIN_START).str.to_date("%Y-%m-%d")) &
        (pl.col("date") <= pl.lit(TRAIN_END).str.to_date("%Y-%m-%d"))
    )
    valid = df.filter(
        (pl.col("date") >= pl.lit(VALID_START).str.to_date("%Y-%m-%d")) &
        (pl.col("date") <= pl.lit(VALID_END).str.to_date("%Y-%m-%d"))
    )
    test = df.filter(
        (pl.col("date") >= pl.lit(TEST_START).str.to_date("%Y-%m-%d")) &
        (pl.col("date") <= pl.lit(TEST_END).str.to_date("%Y-%m-%d"))
    )

    print(f"   训练集: {len(train)} 行, {train['date'].min()} → {train['date'].max()}")
    print(f"   验证集: {len(valid)} 行, {valid['date'].min()} → {valid['date'].max()}")
    print(f"   测试集: {len(test)} 行, {test['date'].min()} → {test['date'].max()}")

    return train, valid, test


def prepare_lgb_data(df: pl.DataFrame, feature_cols: list[str]):
    """
    为 LightGBM LambdaRank 准备数据
    - X: 特征矩阵
    - y: 标签 (离散化的相关性等级 0-4，基于截面收益率五分位)
    - group: 每个 query group 的大小 (按日期分组, 同一天的股票为一个 group)

    LambdaRank 要求 label 为非负整数。我们将每天的未来收益率
    按截面分位数离散化为 5 档 (0=最差, 4=最好)。
    """
    # 去除 label 为空的行
    df_clean = df.filter(pl.col("label_fwd_return").is_not_null())
    # 去除因子为 NaN 的行 (各因子在前 MOMENTUM_LONG 天会 null)
    for col in feature_cols:
        df_clean = df_clean.filter(pl.col(col).is_not_null())

    # 截面离散化: 每天的收益率分 5 档 → 0,1,2,3,4
    # 使用 rank percentile 方式
    df_clean = df_clean.with_columns(
        (
            (pl.col("label_fwd_return")
             .rank(method="average")
             .over("date")
             / pl.col("label_fwd_return").count().over("date")
             * 5)
            .cast(pl.Int32)
            .clip(0, 4)  # 确保在 [0,4] 范围
        ).alias("label_grade")
    )

    X = df_clean.select(feature_cols).to_numpy()
    y = df_clean["label_grade"].to_numpy().astype(np.int32)

    # LambdaRank 需要 group 信息：同一天内的股票为一组
    groups = df_clean.group_by("date", maintain_order=True).len()["len"].to_numpy()

    print(f"   标签分布: {dict(zip(*np.unique(y, return_counts=True)))}")

    return X, y, groups, df_clean


def train_lgbm_ranker(
    X_train, y_train, group_train,
    X_valid, y_valid, group_valid,
):
    """训练 LightGBM LambdaRank 排序模型"""
    print("\n🚀 开始训练 LightGBM LambdaRank 模型...")

    train_set = lgb.Dataset(X_train, label=y_train, group=group_train)
    valid_set = lgb.Dataset(X_valid, label=y_valid, group=group_valid, reference=train_set)

    params = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "eval_at": [5, 10, 20],
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_child_samples": 50,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "lambda_l1": 0.1,
        "lambda_l2": 1.0,
        "verbose": -1,
        "seed": 42,
    }

    model = lgb.train(
        params,
        train_set,
        num_boost_round=500,
        valid_sets=[train_set, valid_set],
        valid_names=["train", "valid"],
        callbacks=[
            lgb.log_evaluation(period=50),
            lgb.early_stopping(stopping_rounds=30),
        ],
    )

    # 保存模型
    model_path = OUTPUT_DIR / "lgbm_ranker.txt"
    model.save_model(str(model_path))
    print(f"   💾 模型已保存: {model_path}")

    # 特征重要性
    importance = model.feature_importance(importance_type="gain")
    feat_names = [f"{c}_rank" for c in FACTOR_COLS]
    print("\n   📊 特征重要性 (Gain):")
    for name, imp in sorted(zip(feat_names, importance), key=lambda x: -x[1]):
        print(f"      {name:20s}: {imp:.1f}")

    return model


def backtest_topn(test_df: pl.DataFrame, model, feature_cols: list[str], top_n: int = 20):
    """
    月频换仓回测:
    1. 每月第一个交易日, 用模型预测排序
    2. 选 Top N 等权持有
    3. 持有到下月第一个交易日再换仓
    """
    print(f"\n📈 开始月频等权 Top-{top_n} 回测...")

    # 清洗测试数据
    test_clean = test_df.filter(pl.col("label_fwd_return").is_not_null())
    for col in feature_cols:
        test_clean = test_clean.filter(pl.col(col).is_not_null())

    if len(test_clean) == 0:
        print("   ⚠️  测试集清洗后无数据, 跳过回测")
        return

    # 预测
    X_test = test_clean.select(feature_cols).to_numpy()
    scores = model.predict(X_test)
    test_clean = test_clean.with_columns(
        pl.Series("pred_score", scores)
    )

    # 标记月份
    test_clean = test_clean.with_columns(
        pl.col("date").dt.strftime("%Y-%m").alias("month")
    )

    # 获取每月第一个交易日
    rebalance_dates = (
        test_clean
        .group_by("month")
        .agg(pl.col("date").min().alias("rebalance_date"))
        .sort("month")
    )["rebalance_date"].to_list()

    print(f"   换仓日: {len(rebalance_dates)} 个")

    # 逐月换仓
    monthly_returns = []

    for i, rb_date in enumerate(rebalance_dates):
        # 获取换仓日数据
        day_df = test_clean.filter(pl.col("date") == rb_date)

        if len(day_df) < top_n:
            print(f"   ⚠️  {rb_date}: 仅有 {len(day_df)} 只股票, 不足 {top_n}, 跳过")
            continue

        # 按预测得分排序, 选 Top N
        top_stocks = day_df.sort("pred_score", descending=True).head(top_n)

        # 等权持有, 使用平均未来收益率
        avg_return = top_stocks["label_fwd_return"].mean()
        selected_symbols = top_stocks["symbol"].to_list()

        # 基准：全市场等权
        benchmark_return = day_df["label_fwd_return"].mean()

        monthly_returns.append({
            "date": str(rb_date),
            "portfolio_return": float(avg_return),
            "benchmark_return": float(benchmark_return),
            "excess_return": float(avg_return - benchmark_return),
            "num_stocks": len(top_stocks),
            "top_stocks_sample": selected_symbols[:5],
        })

        print(f"   {rb_date}: 组合={avg_return:+.2%}, "
              f"基准={benchmark_return:+.2%}, "
              f"超额={avg_return - benchmark_return:+.2%}")

    if not monthly_returns:
        print("   ⚠️  无有效换仓月份")
        return

    # 汇总
    port_returns = [r["portfolio_return"] for r in monthly_returns]
    bench_returns = [r["benchmark_return"] for r in monthly_returns]
    excess_returns = [r["excess_return"] for r in monthly_returns]

    # 累计收益 (简单相乘)
    cum_port = np.prod([1 + r for r in port_returns]) - 1
    cum_bench = np.prod([1 + r for r in bench_returns]) - 1
    cum_excess = cum_port - cum_bench

    # 月度胜率
    win_rate = sum(1 for r in excess_returns if r > 0) / len(excess_returns)

    # 信息比率 (年化)
    excess_arr = np.array(excess_returns)
    ir = excess_arr.mean() / (excess_arr.std() + 1e-8) * np.sqrt(12)

    print(f"\n{'='*55}")
    print(f"📊 回测汇总")
    print(f"{'='*55}")
    print(f"   测试期间: {monthly_returns[0]['date']} → {monthly_returns[-1]['date']}")
    print(f"   换仓次数: {len(monthly_returns)}")
    print(f"   组合累计: {cum_port:+.2%}")
    print(f"   基准累计: {cum_bench:+.2%}")
    print(f"   超额累计: {cum_excess:+.2%}")
    print(f"   月度胜率: {win_rate:.1%}")
    print(f"   信息比率: {ir:.2f}")
    print(f"{'='*55}")

    # 保存详细结果
    result_path = OUTPUT_DIR / "backtest_results.json"
    result_data = {
        "summary": {
            "cum_portfolio_return": round(cum_port, 4),
            "cum_benchmark_return": round(cum_bench, 4),
            "cum_excess_return": round(cum_excess, 4),
            "monthly_win_rate": round(win_rate, 4),
            "information_ratio": round(ir, 4),
            "num_rebalance": len(monthly_returns),
        },
        "monthly_detail": monthly_returns,
    }
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(result_data, f, ensure_ascii=False, indent=2)
    print(f"   💾 详细结果已保存: {result_path}")

    return result_data


def main():
    print("=" * 60)
    print("  多因子 LightGBM 排序策略 Pipeline")
    print("=" * 60)

    # Step 1: 加载数据
    print("\n" + "─" * 40)
    print("Step 1/6: 加载日线数据")
    print("─" * 40)
    df = load_all_stocks(DATA_DIR)

    # Step 2: 计算因子
    print("\n" + "─" * 40)
    print("Step 2/6: 计算 Alpha 因子")
    print("─" * 40)
    df = compute_factors(df)

    # Step 3: 截面标准化
    print("\n" + "─" * 40)
    print("Step 3/6: 截面 Rank 标准化")
    print("─" * 40)
    rank_cols = [f"{c}_rank" for c in FACTOR_COLS]
    df = cross_sectional_rank_normalize(df, FACTOR_COLS)

    # Step 4: 生成标签
    print("\n" + "─" * 40)
    print("Step 4/6: 生成标签")
    print("─" * 40)
    df = generate_labels(df)

    # 保存完整因子表 (方便后续复用)
    factor_path = OUTPUT_DIR / "factor_table.parquet"
    df.write_parquet(factor_path)
    print(f"\n   💾 因子表已保存: {factor_path}")

    # Step 5: 切分 + 训练
    print("\n" + "─" * 40)
    print("Step 5/6: 时间切分 & 模型训练")
    print("─" * 40)
    train_df, valid_df, test_df = split_dataset(df)

    feature_cols = rank_cols  # 使用 Rank 标准化后的因子
    X_train, y_train, group_train, train_clean = prepare_lgb_data(train_df, feature_cols)
    X_valid, y_valid, group_valid, valid_clean = prepare_lgb_data(valid_df, feature_cols)

    print(f"\n   训练集: {X_train.shape}, groups={len(group_train)}")
    print(f"   验证集: {X_valid.shape}, groups={len(group_valid)}")

    model = train_lgbm_ranker(X_train, y_train, group_train, X_valid, y_valid, group_valid)

    # Step 6: 回测
    print("\n" + "─" * 40)
    print("Step 6/6: 月频等权 Top-20 回测")
    print("─" * 40)
    backtest_topn(test_df, model, feature_cols, top_n=TOP_N)

    print("\n✅ Pipeline 全部完成!")


if __name__ == "__main__":
    main()
