# A股中小盘多因子量化选股

基于 vnpy 4.3.0 + Tushare + LightGBM 的中证1000多因子选股策略。

## 核心成果

| 指标 | 值 |
|---|---|
| Walk-Forward 6年月频超额 | **+159%** (2020-2025) |
| 年均正超额比例 | 4/6 年 |
| 最稳定因子 | 分析师覆盖度、评级、一致预期 EPS |
| 策略 Sharpe (月频) | 0.76 |

## 项目结构

```
scripts/
├── factor_pipeline_v5.py    # 当前最新 Pipeline (30因子)
├── walk_forward_v5.py       # Walk-Forward 6-fold 验证
├── factor_pipeline_v4.py    # v4 Tushare版 (有bug, 仅参考)
├── factor_pipeline_v3.py    # v3 BaoStock版 (废弃)
├── factor_pipeline_v2.py    # v2 (废弃)
└── factor_pipeline.py       # v1 (废弃)
```

## 数据要求

需要在 `data/` 目录下放置 Tushare 全A数据：
- `stock_daily.parquet` — 全A日频行情
- `index_daily/000852.SH.parquet` — 中证1000成分股
- `ci_l1_daily.parquet` — 中信一级行业
- `report_rc_daily.parquet` — 卖方盈利预测

## 运行

```bash
# 运行 v5 Pipeline
python scripts/factor_pipeline_v5.py

# 运行 Walk-Forward 验证
python scripts/walk_forward_v5.py
```

## 迭代历史

v1(10因子) → v2(20因子+IC筛选) → v3(行业中性化) → v4(Tushare+CSI1000) → **v5(TTM滞后+交易成本+分析师因子+ValuePCA)**

详见 `docs/handoff_report.md`
