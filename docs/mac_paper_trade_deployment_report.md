# Mac 模拟盘部署与上传清单报告

> 版本 1.1 - 2026-03-25
> 目标：评估当前项目能否直接迁移到 Mac 上跑定时任务，并给出上传清单

## 1. 结论先说

当前项目可以拆成两种部署方式：

1. **最小执行节点**
   - 只在 Mac 上跑 `paper_trade_runner.py --phase close/execute`
   - 这种方式可以落地
   - 但需要把数据、信号文件和状态文件同步过去

2. **完整研究 + 执行节点**
   - 在 Mac 上同时跑 `tushare_daily_updater.py`、`factor_pipeline_v5.py`、`signal_generator.py`、`paper_trade_runner.py`
   - 核心研究/执行链路里的路径硬编码问题已经修正
   - 现在的主要问题不再是代码路径，而是数据文件和运行时状态不会随 git 自动同步

所以，严格来说：

- **Mac 上跑定时模拟盘是可行的**
- 但**直接 clone 当前仓库就上线，不可行**

## 2. 当前 git 看到的关键情况

本地仓库当前需要注意两件事：

### 2.1 git 本身有 safe.directory 问题

普通 `git status` 当前会报：

- `detected dubious ownership in repository`

这不是代码问题，是当前 Windows 目录所有权和 Git 安全策略冲突。

临时查看可以用：

```bash
git -c safe.directory=E:/15py/vnpy status --short
```

### 2.2 当前有一批关键文件还没进 git

本地 git 状态里，和这次工作直接相关、建议尽快纳入版本控制的文件包括：

1. `scripts/tushare_daily_updater.py`
2. `tests/test_tushare_daily_updater.py`
3. `docs/paper_trade_data_requirements.md`
4. `docs/tushare_daily_updater_report.md`
5. `docs/tushare_daily_updater_review_plan.md`
6. `docs/index.rst`
7. `pyproject.toml`
8. `install_osx.sh`
9. `install.sh`
10. `install.bat`

另外：

- `docs/tushare.md` 含敏感凭据，**不建议直接上传到远端仓库**
- `.tushare_updater_test_runs/` 是测试临时目录，已经加入 `.gitignore`，不应上传

## 3. 现在直接搬到 Mac 的真正阻塞点

### 3.1 核心研究/执行链路的路径硬编码已修正

下面这条核心链路现在已经改为基于仓库根目录解析路径：

1. `scripts/tushare_daily_updater.py`
2. `scripts/factor_pipeline_v5.py`
3. `scripts/signal_generator.py`
4. `scripts/paper_trade_runner.py`

也就是说：

- 这几份脚本现在可以跟随仓库路径迁移到 Mac / Linux
- 不再要求目标机器存在 `E:/15py/vnpy`

但还要注意：

- 历史/辅助脚本里仍有旧的 Windows 绝对路径
- 比如 `walk_forward_v5.py`、`factor_pipeline_v4.py`、`download_enhanced.py` 等
- 这些脚本不属于当前“每日研究 + 模拟盘执行”的最小必需链路，但如果你将来要在 Mac 上继续跑历史研究，也要继续清理

### 3.2 git 默认不会把大多数运行时数据带过去

`.gitignore` 当前明确忽略：

1. `data/`
2. `research_lab/`

虽然 `research_lab/ml_output_v5/` 下少量小文件被反向纳入，但大部分运行时资产仍不会跟着 git clone 到 Mac。

所以你不能指望：

```bash
git clone ...
```

之后就直接能跑。

当前真正的阻塞点已经变成：

1. 数据大文件没有随 git 带过去
2. `paper_trading` 状态目录没有随 git 带过去
3. 目标机器上的 Python 依赖和本地运行环境还要单独准备

## 4. 如果只想让 Mac 跑“最小模拟盘执行”，要上传什么

这是最现实、最容易落地的方案。

目标：

- Mac 只负责每天定时执行 `close` 和 `execute`
- 研究侧和大数据更新可以继续在主机上做，或者手工同步

### 4.1 必须上传到 git 的代码文件

至少要保证这些代码在远端仓库里：

1. `scripts/paper_trade_common.py`
2. `scripts/paper_trade_prepare.py`
3. `scripts/paper_trade_execute.py`
4. `scripts/paper_trade_mark_to_market.py`
5. `scripts/paper_trade_reconcile.py`
6. `scripts/paper_trade_runner.py`
7. `docs/paper_trade_runner_usage.md`
8. `docs/phase5_paper_trading_workflow.md`
9. `docs/execution_spec.md`

### 4.2 必须手工同步到 Mac 的运行时文件

这些文件因为被 `.gitignore` 忽略，必须额外复制：

1. `data/stock_daily.parquet`
2. `research_lab/ml_output_v5/v5_top30_monthly_v4a_rebalance.csv`
3. `research_lab/paper_trading/state/latest_state.json`

如果你想保留完整模拟盘历史，而不只是续跑当前账户，建议整个同步：

1. `research_lab/paper_trading/account/`
2. `research_lab/paper_trading/positions/`
3. `research_lab/paper_trading/orders/`
4. `research_lab/paper_trading/fills/`
5. `research_lab/paper_trading/journal/`
6. `research_lab/paper_trading/state/`

### 4.3 这个最小方案的特点

优点：

1. 最快能落地
2. 不依赖 `factor_pipeline_v5.py` 的 Windows 绝对路径
3. Mac 只做调度和状态推进，复杂度低

限制：

1. 新的 `rebalance.csv` 还要从别处生成后再同步过去
2. `stock_daily.parquet` 也要持续同步

## 5. 如果想让 Mac 跑“完整研究 + 执行”，要上传什么

这是你最终更想要的形态，但当前还差一步路径改造。

### 5.1 代码层必需文件

除了上面的 runner 脚本，还需要：

1. `scripts/tushare_daily_updater.py`
2. `scripts/factor_pipeline_v5.py`
3. `scripts/signal_generator.py`
4. `research_lab/ml_output_v5/lgbm_best_v5.txt`

### 5.2 数据层必需文件

至少需要：

1. `data/stock_daily.parquet`
2. `data/index_daily/000852.SH.parquet`
3. `data/report_rc_daily.parquet`
4. `data/ci_l1_daily.parquet`

如果你打算继续使用当前 updater 里那套 `INDEX_LIST` 全量更新逻辑，最好连下面这批一起同步过去：

1. `data/index_daily/000001.SH.parquet`
2. `data/index_daily/000016.SH.parquet`
3. `data/index_daily/000300.SH.parquet`
4. `data/index_daily/000852.SH.parquet`
5. `data/index_daily/000905.SH.parquet`
6. `data/index_daily/000906.SH.parquet`
7. `data/index_daily/399001.SZ.parquet`
8. `data/index_daily/399006.SZ.parquet`
9. `data/index_daily/932000.CSI.parquet`

### 5.3 可选但建议同步的缓存/输出

这些不是绝对必须，但能减少首次运行成本：

1. `research_lab/ml_output_v5/factor_table_v5.parquet`
2. `research_lab/ml_output_v5/*_rebalance.csv`
3. `research_lab/ml_output_v5/*_latest.csv`
4. `research_lab/ml_output_v5/*_summary.json`

## 6. Mac 定时任务怎么挂

如果目标平台是 macOS，我建议用：

1. `launchd`

不建议继续沿用：

1. PM2

最小执行节点建议 2 个常驻任务：

1. `09:35` → `python scripts/paper_trade_runner.py --signal-name v5_top30_monthly_v4a --phase execute`
2. `17:00` 或 `17:10` → `python scripts/paper_trade_runner.py --signal-name v5_top30_monthly_v4a --phase close`

如果以后把完整研究链路也迁过去，再补：

1. `17:00` → `python scripts/tushare_daily_updater.py --date YYYYMMDD`
2. 调仓观察日收盘后 → `factor_pipeline_v5.py`
3. 调仓观察日收盘后 → `signal_generator.py`
4. 最后再跑 `paper_trade_runner.py --phase close`

## 7. 我对“先上传什么”的建议

按顺序来，最稳妥：

### 第一批：先 commit 到你的私有仓库

1. `scripts/tushare_daily_updater.py`
2. `tests/test_tushare_daily_updater.py`
3. `docs/paper_trade_data_requirements.md`
4. `docs/tushare_daily_updater_report.md`
5. `docs/tushare_daily_updater_review_plan.md`
6. `docs/mac_paper_trade_deployment_report.md`
7. `docs/paper_trade_runner_usage.md`
8. `docs/index.rst`
9. `pyproject.toml`
10. `install_osx.sh`

### 第二批：单独同步到 Mac 的大文件

如果你先走“最小执行节点”：

1. `data/stock_daily.parquet`
2. `research_lab/ml_output_v5/v5_top30_monthly_v4a_rebalance.csv`
3. `research_lab/paper_trading/` 整个目录

如果你要一步到位做“完整研究 + 执行节点”，再额外同步：

1. `data/index_daily/`
2. `data/report_rc_daily.parquet`
3. `data/ci_l1_daily.parquet`
4. `research_lab/ml_output_v5/lgbm_best_v5.txt`
5. `research_lab/ml_output_v5/factor_table_v5.parquet`（可选）

## 8. 一句话建议

如果你的目标是尽快在 Mac 上稳定跑起来，**先部署“最小执行节点”**，不要一上来就要求 Mac 同时承担数据更新、研究计算、信号生成和模拟执行四件事。

当前最合理的路径是：

1. 先把代码和小文件 commit 到私有仓库
2. 再把 `stock_daily.parquet + rebalance.csv + paper_trading 状态目录` 同步到 Mac
3. 用 `launchd` 先跑 `close/execute`
4. 等路径去平台化之后，再把 `tushare_daily_updater.py` 和 `factor_pipeline_v5.py` 整体迁过去
