# A股中小盘多因子量化选股 — 完整项目交接报告

> 截至 2026-03-26，基于 vnpy 4.3.0 框架
>
> 重要说明：
> 1. `scripts/factor_pipeline_v5.py` 已在 2026-03-26 修复 3 个关键时序问题：分析师前视偏差、前瞻标签先过滤后 `shift()`、`biweekly` 回测期限不一致。
> 2. 本文中的历史收益表和因子稳定性结果，主要来自修复前的历史产物，仅可作为项目演进参考，不能直接视为修复后模型的最新业绩。
> 3. 修复后的正式结果，应以重新运行 `factor_pipeline_v5.py`、`walk_forward_v5.py`、`signal_generator.py` 后生成的文件为准。

---

## 1. 项目概述

**目标**：在中证1000（A股中小盘）中，用多因子 LightGBM 模型选出每期 Top-30 持仓，获取超额收益。

**核心结论**（Walk-Forward 6年验证）：
- 月频累计超额 **+159.02%**（2020-2025），4/6 年有正超额
- 最稳定因子：**分析师覆盖度 + 评级 + 一致预期 EPS**（6/6 folds Top-5）
- 策略在牛市（2020/2025）极强，熊市（2022/2023）靠行业中性化存活

---

## 2. 迭代历史

| 版本 | 数据源 | 选股池 | 因子数 | 月频超额 | 关键改进 |
|---|---|---|---|---|---|
| v1 | BaoStock | 中证500 | 10 | -2.22% | 基础技术因子 |
| v2 | BaoStock | 中证500 | 20 | -1.77% | IC筛选, 双模型对比 |
| v3 | BaoStock | 中证500 | 26 | **+2.39%** | 行业中性化, EP/BP因子 |
| v4 | Tushare | CSI1000 | 27 | +3.76% | 数据升级, 市值因子 |
| v5 | Tushare | CSI1000 | 30 | +0.81% | TTM滞后, 交易成本, 分析师因子, Value PCA |
| v5.2 | Tushare | CSI1000 | 30 | 待重跑 | 修复分析师 as-of、全量前瞻标签、biweekly 期限 |
| **WF** | Tushare | CSI1000 | ~26 | **+159%/6yr** | Walk-Forward 6 fold 验证（历史快照） |

---

## 3. 代码结构

```
repo_root/
├── scripts/
│   ├── factor_pipeline.py           # v1 (废弃)
│   ├── factor_pipeline_v2.py        # v2 (废弃)
│   ├── factor_pipeline_v3.py        # v3 BaoStock版 (废弃)
│   ├── factor_pipeline_v4.py        # v4 Tushare版 (有bug, 仅参考)
│   ├── factor_pipeline_v5.py        # ⭐ v5.2 当前最新 Pipeline
│   ├── signal_generator.py          # ⭐ 复用 v5.2 口径生成信号/调仓文件
│   ├── walk_forward_v5.py           # ⭐ Walk-Forward 验证脚本（复用 v5.2）
│   ├── download_csi1000.py          # BaoStock下载 (历史用)
│   ├── download_enhanced.py         # BaoStock增强下载 (历史用)
│   └── inspect_data.py              # 数据探测工具
├── data/                            # ⭐ Tushare数据 (2009-2026.03.20)
│   ├── stock_daily.parquet          # 1.2GB 全A日频 (33列)
│   ├── index_daily/000852.SH.parquet # 中证1000成分股
│   ├── ci_l1_daily.parquet          # 中信一级行业 (30个)
│   ├── report_rc_daily.parquet      # 卖方盈利预测
│   └── 数据使用说明.md
├── research_lab/
│   ├── ml_output_v5/                # v5 输出 (模型+回测)
│   └── ml_output_wf/               # Walk-Forward 输出
│       └── walk_forward_results.json # 完整6年结果
```

---

## 4. 数据字段速查

### stock_daily.parquet (全A日频, 双层索引 trade_date × ts_code)

| 字段 | 含义 | 用途 |
|---|---|---|
| `open/high/low/close` | OHLC (**未复权**) | 因子计算需前复权 |
| `pct_chg` | 涨跌幅 (%) | ⭐ 收益率计算用这个 |
| `vol` | 成交量 (手) | Amihud 等因子 |
| `amount` | 成交额 (千元) | Amihud 分母 |
| `pe_ttm` | 市盈率TTM | EP因子 (需滞后20日) |
| `pb` | 市净率 | BP因子 (需滞后20日) |
| `ps_ttm` | 市销率TTM | SP因子 (需滞后20日) |
| `turnover_rate_f` | 换手率 (自由流通) | 换手因子 |
| `total_mv` | 总市值 (万元) | ln(市值)因子 |
| `adj_factor` | 复权因子 | 前复权: `price × adj/latest_adj` |
| `is_st` | ST标记 | 过滤条件 |

### index_daily/000852.SH.parquet (中证1000)

| 字段 | 含义 |
|---|---|
| `con_codes` | `List[String]` 当日成分股代码列表 |
| `trade_date` | datetime |

### ci_l1_daily.parquet (中信一级行业)

| 字段 | 含义 |
|---|---|
| `con_codes` | `List[String]` 当日行业成分股 |
| `l1_name` | 行业名 (30个) |

### report_rc_daily.parquet (卖方预测)

| 字段 | 含义 |
|---|---|
| `report_date` | 研报日期 |
| `ts_code` | 股票代码 |
| `eps` | 预测每股收益 |
| `rating` | 评级 (买入/增持/中性/减持/卖出) |

---

## 5. v5 Pipeline 架构

```mermaid
graph TD
    A[stock_daily.parquet] --> B[过滤: vol>0, is_st=0]
    G[report_rc_daily] --> H[按 ts_code+report_date 聚合]
    B --> I[left join 分析师报告日聚合]
    H --> I
    I --> J[前复权 adj_close/open/high/low]
    J --> K[全量股票上计算 30 个因子]
    K --> L[PCA: EP+SP+BP → value_score]
    L --> M[全量股票上计算前瞻收益 10d/20d]
    C[000852.SH con_codes] --> N[inner join → CSI1000选股池]
    M --> N
    E[ci_l1_daily con_codes] --> O[left join → 行业标签]
    N --> O
    O --> P[截面 Rank 标准化]
    P --> Q[20日标签行业中性化]
    Q --> R[IC 筛选 → ~26 因子]
    R --> S[LightGBM Huber 回归]
    S --> T[回测: 月频20d / 双周10d Top-30]
    T --> U[扣交易成本 1.5‰/side]
```

### 因子清单 (30个)

| 类别 | 因子 | 说明 |
|---|---|---|
| **动量** (3) | `momentum_5/20/60` | 前复权价格比 |
| **波动** (4) | `volatility_20`, `downside_vol`, `amplitude_20`, `atr_20` | 日收益波动 |
| **量价** (6) | `turnover_mean`, `vol_price_div`, `volume_change`, `vol_ratio_5_20`, `amihud_20`, `gap_ratio` | |
| **形态** (3) | `upper_shadow`, `lower_shadow`, `return_skew` | |
| **技术** (4) | `rsi_14`, `close_ma_bias`, `price_accel`, `risk_adj_mom_20` | |
| **估值** (3→1) | `ep_ttm + bp + sp_ttm → value_score` (PCA) | TTM滞后20日 |
| **换手** (3) | `turn_rate_ma20`, `turn_rate_change`, `pe_change_20` | |
| **规模** (1) | `ln_total_mv` | ln(总市值) |
| **分析师** (3) | `analyst_coverage_3m`, `consensus_eps_3m`, `avg_rating_3m` | 报告日聚合后, 近63个交易日滚动 |

### 关键设计决策

| 决策 | 选择 | 原因 |
|---|---|---|
| 收益率计算 | `pct_chg/100` 而非复权close比 | 避免未来adj_factor泄露 |
| 前向标签 | `Π(1+r_i)-1` 复合收益 | 比价格比更鲁棒 |
| 标签计算顺序 | 先全量股票算标签, 再过滤 CSI1000 | 避免成分股切换造成 `shift()` 跨时点跳跃 |
| TTM因子延迟 | 20交易日 | 避免财报公告期偏差 |
| Value PCA | EP+SP+BP第一主成分 | 解决3因子共线性 |
| 分析师口径 | 按报告日聚合 + 63日滚动 | 避免月内前视偏差 |
| 交易成本 | 1.5‰/side, 仅换手部分 | 接近A股实际成本 |
| 回测期限映射 | `monthly→20d`, `biweekly→10d` | 避免持有期重叠导致解释失真 |
| 模型 | Huber Regression (非LambdaRank) | 验证IC一般更高 |

---

## 6. Walk-Forward 结果 (历史快照)

> 下表为修复前历史结果，保留用于回顾旧版本表现。修复后的正式结果需要重新跑 `scripts/walk_forward_v5.py` 更新。

### 月频 TOP-30 各年表现

| 年份 | 组合 | 基准 | 超额 | Sharpe | 胜率 | MDD | 判定 |
|---|---|---|---|---|---|---|---|
| 2020 | +45.95% | -0.23% | **+46.18%** | 1.76 | 73% | 14.3% | ✅ 大胜 |
| 2021 | +25.70% | +26.89% | -1.19% | 1.98 | 36% | 2.8% | ❌ 略输 |
| 2022 | -2.01% | -20.77% | **+18.76%** | -0.06 | 73% | 23.6% | ✅ 熊市防御 |
| 2023 | +4.01% | +4.99% | -0.98% | 0.25 | 50% | 11.9% | ❌ 打平 |
| 2024 | +11.01% | -0.10% | **+11.10%** | 0.25 | 58% | 26.6% | ✅ |
| 2025 | +44.86% | +34.64% | **+10.21%** | 3.45 | 64% | 4.8% | ✅ |
| **总计** | **+200.68%** | **+41.66%** | **+159.02%** | **0.76** | **59%** | **30.5%** | **4/6 ✅** |

### 因子稳定性 (Top-5 出现次数/6 folds)

```
analyst_coverage_3m_rank   6/6  ██████  ← 最关键因子
avg_rating_3m_rank         6/6  ██████
consensus_eps_3m_rank      6/6  ██████
value_score_rank           6/6  ██████
ln_total_mv_rank           5/6  █████
```

### 关键发现

1. **分析师因子是真实 alpha**：6/6 folds 全部进 Top-5，且 importance 远高于技术因子。这不是过拟合。
2. **2022 熊市验证**：基准 -20.77%，组合仅 -2.01%（超额 +18.76%）。行业中性化 + 分析师因子在下跌市中表现优异。
3. **2021/2023 弱势**：在市场无明显方向时超额微负，说明策略需要一定的市场波动才能发挥。
4. **MDD 30.48%** 来自 2024 年 Fold（26.6%），实盘需要加风控。

---

## 7. 已知问题 & 技术债

| 问题 | 严重性 | 说明 |
|---|---|---|
| 前复权用了未来adj_factor | ⚠️ 中 | 价格类因子(momentum等)受影响, 但收益率已用pct_chg修正 |
| 未过滤涨跌停 | ⚠️ 中 | 涨停买不进、跌停卖不出, 实盘需加过滤 |
| 未考虑停复牌 | ⚠️ 中 | 停牌股无法交易, 需排除 |
| Walk-Forward 无验证集 | ⚠️ 低 | 每个fold只有train/test, 未做early stopping |
| 半年周期报告延迟 | ⚠️ 低 | TTM滞后20日可能不够, 半年报延迟可达3-4个月 |
| 文档中的收益结果是历史快照 | ⚠️ 中 | 2026-03-26 修复后需重跑 research / WF / signal 产物并回填文档 |

---

## 8. 下一步工作建议

### 优先级 1: 重跑修复后的研究产物

- 运行 `python scripts/factor_pipeline_v5.py`
- 运行 `python scripts/walk_forward_v5.py`
- 运行 `python scripts/signal_generator.py --signal-name v5_top30_monthly`
- 用新产物更新 `research_lab/ml_output_v5/`、`research_lab/ml_output_wf/` 和本文的收益表

### 优先级 2: 涨跌停过滤

```python
# 在 backtest 选股时:
# - 排除 close == up_limit 的股票 (涨停买不进)
# - 排除 close == down_limit 的股票 (跌停卖不出)
# stock_daily 已有 up_limit / down_limit 字段
```

### 优先级 3: 更精细的分析师因子

当前已升级为“报告日聚合 + 63日滚动”，下一步可进一步扩展：
- **EPS 修正因子**: 近20/60个交易日 consensus_eps 的变化方向
- **目标价上行空间**: `max_price / current_price - 1`（report_rc_daily 有 `max_price/min_price`）
- **研报密度因子**: 近 20 个交易日研报数量
- **评级漂移因子**: 近期评级上调/下调的净变化

### 优先级 4: 风险管理

- 单行业持仓上限 (如不超过 30% × 30 = 9 只)
- 动态 Top-N (根据模型 score 分布自适应选股数)
- 最大回撤止损 (组合 MDD > 15% 时降仓)

---

## 9. 运行指南

```bash
# 环境: conda base, Python 3.x
# 依赖: polars, lightgbm, numpy, scipy, scikit-learn

# 运行 v5 Pipeline (单次训练+回测, ~3min)
cd repo_root
python scripts/factor_pipeline_v5.py

# 运行 Walk-Forward (6fold滚动验证, ~3min)
python scripts/walk_forward_v5.py

# 输出目录
# research_lab/ml_output_v5/   → 模型, IC, 回测JSON
# research_lab/ml_output_wf/   → Walk-Forward 完整结果
```

---

## 10. 配置速查

| 参数 | v5 值 | Walk-Forward 值 | 说明 |
|---|---|---|---|
| `FORWARD_DAYS` | 20 | 20 | 月频前向标签天数 |
| `WIN_10` | 10 | 10 | 双周频前向标签天数 |
| `TOP_N` | 30 | 30 | 每期选股数 |
| `TTM_LAG` | 20 | 20 | 财报因子滞后 |
| `COST_BPS` | 15 | 15 | 单边交易成本 (万分之) |
| `IC_THRESHOLD` | 0.01 | 0.01 | IC筛选阈值 |
| 训练集 | 2015-2024.06 | 滚动4年 | |
| 模型 | Huber + LambdaRank对比 | Huber only (省时) | |
| `num_boost_round` | 2000 | 500 | WF用较小树数防过拟合 |
| `biweekly` 回测 | `label_fwd_return_10` | `label_fwd_return_10` | 与 10 个交易日再平衡对齐 |
