# Git 同步建议

> 版本 1.0 - 2026-03-25
> 目的：明确当前应该先把哪些文件纳入 git，哪些文件不应直接上传

## 1. 当前建议先提交的文件

优先纳入版本控制：

1. `scripts/tushare_daily_updater.py`
2. `scripts/factor_pipeline_v5.py`
3. `tests/test_tushare_daily_updater.py`
4. `docs/ai_onboarding_reading_order.md`
5. `docs/paper_trade_data_requirements.md`
6. `docs/tushare_daily_updater_report.md`
7. `docs/tushare_daily_updater_review_plan.md`
8. `docs/mac_paper_trade_deployment_report.md`
9. `docs/paper_trade_runner_usage.md`
10. `docs/index.rst`
11. `.gitignore`
12. `pyproject.toml`
13. `install_osx.sh`

## 2. 当前不建议直接上传的文件

下面这些文件要么含敏感信息，要么不属于代码资产：

1. `docs/tushare.md`
   - 含 Token / API Key

2. `data/`
   - 体积大，且当前被 `.gitignore` 忽略

3. `research_lab/paper_trading/`
   - 这是运行时状态目录，建议单独同步，不建议直接混入代码仓库

4. `research_lab/ml_output_v5/factor_table_v5.parquet`
   - 体积很大，适合单独同步

## 3. 推荐提交顺序

推荐分两次提交：

### 第一提交：代码与文档收口

包含：

1. updater 代码
2. 路径跨平台修正
3. 测试
4. 文档对齐

### 第二提交：安装与环境文件

包含：

1. `pyproject.toml`
2. `install_osx.sh`
3. 其他安装脚本

## 4. 一句话建议

先把“代码 + 测试 + 文档”提交到私有仓库，再用 U 盘或网盘同步 `data/` 和 `research_lab/paper_trading/`，这是当前最稳妥的 git 策略。
