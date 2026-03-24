# Phase 4 工作报告：真实交易约束 + 流程固化

> 截至 2026-03-24
> 工作目录：`E:\15py\vnpy`

---

## 1. 本轮工作目标

在 Phase 3（研究→执行闭环对齐）完成后，本轮工作目标是：

1. 定义并落地执行规范（T/T+1 时点、涨跌停、停牌、未成交处理）
2. 将约束嵌入信号生成和策略执行中
3. 重跑回测并量化约束对收益的影响
4. 将整个流程固化为一键 pipeline

---

## 2. 新增与修改的代码

### 2.1 新增文件

#### `docs/execution_spec.md`

执行规范文档，定义：

- 信号日 T（观测因子、跑模型）→ 执行日 T+1（以开盘价执行）
- 涨停判定：T+1 `open_price >= up_limit` → 买不进，保留现金
- 跌停判定：T+1 `open_price <= down_limit` → 卖不出，继续持仓
- 停牌判定：T+1 无行情 → 同上
- 未成交处理：不补位，允许组合 < N 只

#### `scripts/run_pipeline.py`

一键 pipeline 脚本，链式执行：

```
signal_generator → vnpy_signal_backtest → compare_research_execution
```

支持参数：`--skip-factors`, `--steps`, `--signal-name`, `--output-tag`

### 2.2 修改文件

#### `scripts/signal_generator.py`

- 新增 `build_trading_calendar()`：从 `stock_daily.parquet` 提取交易日历
- 新增 `shift_signal_to_t1()`：信号 datetime 从 T 日移至 T+1
- 新增 `shift_actions_to_t1()`：人工调仓 CSV 同步从 T 日移至 T+1，并保留 `observation_date`
- 新增 `--no-t1-shift` flag 保持向后兼容

#### `scripts/vnpy_signal_backtest.py`

- `sync_daily_bars` 额外写入 `up_limit`, `down_limit` 到 daily parquet
- 新增 `build_tradability_table()`：构建 `(date, vt_symbol) -> {up_limit, down_limit, open}` 查找表
- 将 tradability table 传入策略 setting
- 新增 `--trade-on-signal-bar`，当 signal `datetime` 已代表执行日时，允许在该 bar 直接按开盘价撮合
- 回测结束后提取 `rebalance_diagnostics` 输出 CSV
- 新增 `--output-tag` 参数

#### `scripts/compare_research_execution.py`

- 新增 v4a 场景统计加载
- 新增 `v4a_total_drag_vs_baseline` 指标
- 新增 `--signal-name`, `--tag`, `--signal-path`, `--baseline-signal-name` 参数
- 对比周期改为从 signal parquet 自身的执行日日期推导，不再错误复用 baseline 周期

#### `vnpy/alpha/strategy/strategies/top_n_signal_strategy.py`

完整重写，核心逻辑变更：

1. 先卖后买：检查 T+1 是否跌停/停牌（卖不出则继续持仓）
2. 买入过滤：检查 T+1 是否涨停/停牌（买不进则保留现金）
3. 等权分配：卖不出的仓位锁定为当前持仓，不再被等权目标二次改写
4. 诊断日志：每次调仓记录全部约束命中情况

#### `vnpy/alpha/strategy/backtesting.py` + `vnpy/alpha/strategy/template.py`

- 回测引擎新增 `trade_on_signal_bar` 模式
- `execute_trading()` 新增 `price_mode`，支持按 `open` 或 `close` 定价
- 当 signal `datetime` 表示执行日 T+1 时，改为“先生成订单，再在当前 bar 撮合”，避免误变成 T+2 成交

---

## 3. 关键结果

### 3.1 新旧收益对比

| 口径 | 累计收益 |
|------|---------|
| 研究口径 | `25.20%` |
| 真实市场路径口径（按 v4a 执行日 T+1 对齐） | `18.84%` |
| vnpy 基线执行口径（Phase 3，同日执行，仅作参考） | `20.97%` |
| **vnpy v4a 执行口径（Phase 4，修正后）** | **`15.04%`** |

### 3.2 差异拆解

| 差异来源 | 损失 |
|---------|------|
| 研究→v4a 市场路径（T+1 执行日对齐） | 6.36pp |
| v4a 市场路径→v4a 执行（手续费+整手+现金+真实约束） | 3.80pp |
| **基线执行→v4a（作为 Phase 3 参考口径）** | **5.93pp** |
| **研究→v4a 总差异** | **10.16pp** |

补充说明：

- `20.97%` 的 baseline 执行结果来自 Phase 3 的“同日执行”基线，不与 `18.84%` 的 v4a 市场路径直接构成一条链
- v4a 的主比较链应理解为：`25.20%` → `18.84%` → `15.04%`

### 3.3 v4a 统计指标

| 指标 | 值 |
|------|---|
| 累计收益 | 15.04% |
| 年化收益 | 20.63% |
| Sharpe | 1.35 |
| 最大回撤 | -8.64% |
| 总手续费 | ¥18,296 |
| 总成交笔数 | 374 |
| 回测区间 | 2025-07-02 至 2026-03-23 |

### 3.4 调仓诊断日志

| 日期 | 目标 | 买入 | 涨停 | 买停牌 | 卖出 | 跌停 | 卖停牌 | 持仓 | 现金% |
|------|------|------|------|--------|------|------|--------|------|-------|
| 2025-07-02 | 30 | 30 | 0 | 0 | 0 | 0 | 0 | 30 | 0.0% |
| 2025-08-04 | 30 | 26 | 0 | 0 | 26 | 0 | 0 | 30 | 0.0% |
| 2025-10-10 | 30 | 16 | 0 | 0 | 16 | 0 | 0 | 30 | 0.0% |
| 2025-11-04 | 30 | 17 | 0 | 0 | 17 | 0 | 0 | 30 | 0.0% |
| 2025-12-02 | 30 | 20 | 0 | 0 | 20 | 0 | 0 | 30 | 0.0% |
| 2026-01-06 | 30 | 27 | **1** | 0 | 28 | 0 | 0 | 29 | 3.3% |
| 2026-02-03 | 30 | 26 | **1** | 0 | 25 | **1** | 0 | 30 | 0.0% |
| 2026-03-03 | 30 | 18 | 0 | 0 | 18 | 0 | 0 | 30 | 0.0% |

---

## 4. 过程中发现的技术问题

### 4.1 BarData 不含涨跌停字段

vnpy 的 `BarData` 只有 OHLCV，无 `limit_up`/`limit_down`。

解决方案：独立构建 tradability lookup table，从 `stock_daily.parquet` 提取精确涨跌停价（含 ST ±5%、科创板 ±20%），通过策略 setting 传入。

### 4.2 Polars datetime 类型不匹配

T+1 移位时 `replace_strict` 因 datetime 精度不一致报错。

解决方案：改用 join-based 方式替换 datetime。

### 4.3 回测引擎的订单撮合时序会把 T+1 执行误推迟到 T+2

原始引擎流程是“先 `cross_order()`，后 `strategy.on_bars()`”。
如果仅把 signal 日期平移到 T+1，而不调整撮合顺序，则订单会在 T+1 这根 bar 才提交，最早只能在下一根 bar 成交。

解决方案：

- 在回测引擎中新增 `trade_on_signal_bar` 模式
- 对 v4a 信号采用“先生成订单，再在当前 bar 按开盘价撮合”的流程

### 4.4 v4a compare 链路最初误接到 baseline 产物

初版 pipeline 在 compare 阶段未显式传入 v4a signal path，且 v4a stats 文件名拼接规则也不一致，导致 `_v4a` 报表名正确但内容仍可能来自 baseline 输入。

解决方案：

- compare 步显式传入 `--signal-path`
- 增加 `--baseline-signal-name`，分别加载 baseline 和 v4a 场景统计
- 对比周期改为从 signal parquet 的执行日日期自身推导

### 4.5 Windows 控制台编码会被 emoji 日志打断 pipeline

`run_pipeline.py` 初版在 Windows `gbk` 控制台打印 `✅/❌`，会触发 `UnicodeEncodeError`。

解决方案：改为纯 ASCII 日志输出。

---

## 5. 输出文件清单

### 5.1 代码文件

- `docs/execution_spec.md`
- `scripts/signal_generator.py`（修改）
- `scripts/vnpy_signal_backtest.py`（修改）
- `scripts/compare_research_execution.py`（修改）
- `scripts/run_pipeline.py`（新增后修正）
- `vnpy/alpha/strategy/backtesting.py`（修改）
- `vnpy/alpha/strategy/template.py`（修改）
- `vnpy/alpha/strategy/strategies/top_n_signal_strategy.py`（重写）

### 5.2 数据文件

- `research_lab/signal/v5_top30_monthly_v4a.parquet`
- `research_lab/ml_output_v5/compare_v4a/v5_top30_monthly_v4a_vnpy_stats.json`
- `research_lab/ml_output_v5/compare_v4a/v5_top30_monthly_v4a_vnpy_daily.parquet`
- `research_lab/ml_output_v5/compare_v4a/v5_top30_monthly_v4a_rebalance_diagnostics.csv`
- `research_lab/ml_output_v5/research_execution_compare_summary_v4a.json`

---

## 6. 当前结论

1. **v4a 策略在修正执行时点和 compare 链路后仍然可行**（Sharpe 1.35 > 1）
2. 按 T+1 执行日对齐后，研究收益 `25.20%` 会先下降到真实市场路径 `18.84%`，再进一步落到实际执行 `15.04%`
3. 涨跌停/停牌命中频率仍然较低（8 个调仓日中仅 2 日触发），收益拖累的主体仍来自执行时点和真实执行约束，而不是极端涨跌停事件本身
4. 整个 pipeline 已固化为一键脚本；在当前环境中使用缓存重跑，完整流程约 7 秒

---

## 7. 建议的下一步

1. 进入模拟盘阶段（Phase 5）：每日收盘后拉取行情 → 生成 T+1 信号 → 记录模拟持仓
2. 持续监控诊断日志，观察涨跌停命中频率随市场环境变化
3. 如需进一步提升收益，可回到因子迭代（但应在 v4a 约束下回测，不再使用 Phase 3 基线）
