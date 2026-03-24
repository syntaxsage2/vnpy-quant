# A股中小盘多因子量化选股

基于 LightGBM + Tushare 数据的中证1000多因子选股策略，含完整的因子计算、模型训练、信号生成和模拟盘执行系统。

## 核心成果

| 指标 | 值 |
|---|---|
| Walk-Forward 6年月频超额 | **+159%** (2020-2025) |
| v5 Research 累计收益 | +25.2% (7个月) |
| v4a 执行回测 (含摩擦) | +15.0%, Sharpe=1.35 |
| 年均正超额比例 | 5/6 年 |
| 策略 Sharpe (月频, 全期) | 0.76 |

## 项目结构

```
scripts/
├── factor_pipeline_v5.py        # 核心: 30因子计算 + LightGBM 训练
├── signal_generator.py          # 模型推理 → 信号生成 → rebalance CSV
├── walk_forward_v5.py           # Walk-Forward 6-fold 验证
├── run_pipeline.py              # 一键: signal → backtest → compare
├── vnpy_signal_backtest.py      # vnpy 引擎回测 (含涨跌停/T+1)
├── compare_research_execution.py # Research vs Execution 拖累分解
│
├── paper_trade_common.py        # 模拟盘: 公共工具 (状态/仓位/订单计划)
├── paper_trade_prepare.py       # 模拟盘: 生成订单计划
├── paper_trade_execute.py       # 模拟盘: 模拟开盘执行
├── paper_trade_mark_to_market.py # 模拟盘: 收盘估值
├── paper_trade_reconcile.py     # 模拟盘: 对账日志
├── paper_trade_runner.py        # 模拟盘: 统一调度入口
│
├── download_csi1000.py          # 数据下载: BaoStock
├── download_enhanced.py         # 数据下载: BaoStock 增强版
└── factor_pipeline_v{1,2,3,4}.py # 历史版本 (仅参考)

tests/
├── test_paper_trade_prepare.py
├── test_paper_trade_execute.py
├── test_paper_trade_mark_to_market.py
├── test_paper_trade_reconcile.py
├── test_paper_trading_workflow.py
└── test_alpha101.py             # Alpha101 因子引擎 (99个因子)

docs/
├── paper_trade_runner_usage.md  # Runner 使用说明
├── phase5_paper_trading_workflow.md
├── phase4_trading_constraints_report.md
├── execution_spec.md
└── handoff_report.md
```

## 快速开始 (Mac / Linux / Windows)

### 1. 环境准备

```bash
# 克隆仓库
git clone https://github.com/Clearner1/vnpy-quant.git
cd vnpy-quant

# 创建虚拟环境
python -m venv .venv
source .venv/bin/activate  # Mac/Linux
# .venv\Scripts\activate   # Windows

# 安装依赖
pip install polars lightgbm numpy scipy scikit-learn pytest
```

### 2. 准备数据

在 `data/` 目录下放置 Tushare 格式的 Parquet 数据文件：

| 文件 | 说明 | 必需 |
|------|------|------|
| `stock_daily.parquet` | 全A日频行情 (trade_date, ts_code, open, high, low, close, up_limit, down_limit, turnover_rate, pe_ttm, pb, ps_ttm, total_mv, ...) | ✅ |
| `index_daily/000852.SH.parquet` | 中证1000成分股 (含 con_codes 列) | ✅ |
| `ci_l1_daily.parquet` | 中信一级行业指数 (含 con_codes 列) | ✅ |
| `report_rc_daily.parquet` | 卖方盈利预测 | ✅ (分析师因子) |

### 3. 运行 Pipeline

```bash
# 完整 Pipeline: 因子计算 → 模型训练 → 回测
python scripts/factor_pipeline_v5.py

# 生成信号 (使用已训练模型)
python scripts/signal_generator.py --signal-name v5_top30_monthly_v4a

# 运行模拟盘 (收盘后)
python scripts/paper_trade_runner.py --signal-name v5_top30_monthly_v4a --phase close
```

### 4. 运行测试

```bash
# 模拟盘单元测试 (不需要数据文件)
pytest tests/test_paper_trade_prepare.py -v
pytest tests/test_paper_trade_execute.py -v
pytest tests/test_paper_trade_mark_to_market.py -v
pytest tests/test_paper_trade_reconcile.py -v
```

## 数据要求

数据来自 Tushare Pro (10000积分权限)，Parquet 格式，双层 MultiIndex (trade_date, ts_code)。

`stock_daily.parquet` 核心字段:
- 行情: `open, high, low, close, pre_close, vol, amount`
- 涨跌停: `up_limit, down_limit`
- 估值: `pe_ttm, pb, ps_ttm, total_mv`
- 换手: `turnover_rate, turnover_rate_f`
- 复权: `adj_factor`
- ST/停牌: `is_st, suspend_type`

## 策略概要

- **选股池**: 中证1000成分股，过滤 ST
- **因子**: 30个 → IC筛选 → 26个入模 (技术17 + 基本面4 + 分析师3 + 流动性2)
- **模型**: LightGBM Regression
- **调仓**: 月频，Top 30 等权
- **执行**: T+1 开盘价，涨停不买/跌停不卖，单边 1.5‰ 佣金

## 迭代历史

v1(10因子) → v2(20因子+IC筛选) → v3(行业中性化) → v4(Tushare+CSI1000) → **v5(TTM滞后+交易成本+分析师因子+ValuePCA)** → Phase4(T+1执行规范) → **Phase5(模拟盘系统)**

详见 `docs/handoff_report.md`
