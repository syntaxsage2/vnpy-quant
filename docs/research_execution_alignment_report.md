# A股多因子项目研究口径与执行口径对齐报告

> 截至 2026-03-24  
> 工作目录：`E:\15py\vnpy`

---

## 1. 本轮工作的目标

本轮工作的核心目标不是继续迭代因子，而是先把“实验室研究结果”和“vnpy 执行结果”打通并对齐。

具体来说，目标分成三步：

1. 把 `factor_pipeline_v5.py` 的研究产物转成 vnpy alpha 可直接消费的 `signal_df`
2. 用 vnpy 的回放引擎实际执行这些信号，得到“执行口径”结果
3. 定量比较“研究口径”和“执行口径”的差异，并拆解差异来源

---

## 2. 本轮新增与修改的代码

### 2.1 新增脚本

#### `scripts/signal_generator.py`

用途：

- 读取 `research_lab/ml_output_v5/lgbm_best_v5.txt`
- 读取 `research_lab/ml_output_v5/factor_table_v5.parquet`
- 输出 vnpy alpha 所需的 `signal_df parquet`
- 同时输出人工可读的调仓清单 CSV

主要输出：

- `research_lab/signal/v5_top30_monthly.parquet`
- `research_lab/ml_output_v5/v5_top30_monthly_rebalance.csv`
- `research_lab/ml_output_v5/v5_top30_monthly_latest.csv`
- `research_lab/ml_output_v5/v5_top30_monthly_summary.json`

#### `scripts/vnpy_signal_backtest.py`

用途：

- 读取信号 parquet
- 自动补齐 `research_lab/daily/` 下缺失的股票日线 parquet
- 自动生成或覆盖 `research_lab/contract.json`
- 用 vnpy alpha 回放引擎执行信号
- 输出逐日资金曲线和统计结果

主要输出：

- `research_lab/ml_output_v5/.../v5_top30_monthly_vnpy_daily.parquet`
- `research_lab/ml_output_v5/.../v5_top30_monthly_vnpy_stats.json`

#### `scripts/compare_research_execution.py`

用途：

- 对比研究回测结果与执行回放结果
- 计算“真实市场路径口径”
- 输出差异拆解报告

主要输出：

- `research_lab/ml_output_v5/research_execution_compare_summary.json`
- `research_lab/ml_output_v5/research_execution_period_compare.csv`

### 2.2 新增策略

#### `vnpy/alpha/strategy/strategies/top_n_signal_strategy.py`

用途：

- 专门消费“稀疏调仓日信号”
- 只在信号日期触发调仓
- 按 Top-N 等权目标生成目标仓位

补充说明：

- 没有直接复用 `equity_demo_strategy.py`
- 原因是 `equity_demo_strategy.py` 更适合“每日连续信号”，不适合当前这种月频/双周频调仓的稀疏信号

### 2.3 兼容性修正

#### `vnpy/alpha/dataset/template.py`

修改内容：

- 将 `alphalens` 改为可选依赖
- 只有真正调用 tear sheet 分析时才要求安装

原因：

- 当前工作只需要信号桥接和执行回放，不应被研究展示依赖阻塞

#### `vnpy/trader/utility.py`

修改内容：

- 将 `talib` 改为懒加载错误代理

原因：

- 当前工作只用到 `round_to`、`extract_vt_symbol` 等基础工具
- 不应因为 `talib` 缺失导致整个 vnpy alpha 运行链条无法导入

#### `vnpy/alpha/strategy/strategies/equity_demo_strategy.py`

修改内容：

- 调整 `AlphaStrategy` 的导入路径，避免触发不必要的顶层依赖链

---

## 3. 产出的信号与执行闭环

### 3.1 生成的信号文件

执行命令：

```bash
python scripts/signal_generator.py --signal-name v5_top30_monthly
```

结果：

- 生成了 8 个调仓日
- 共 240 条信号
- 覆盖 149 只唯一股票
- 首个调仓日：`2025-07-01`
- 最后一个调仓日：`2026-03-02`

对应摘要文件：

- `research_lab/ml_output_v5/v5_top30_monthly_summary.json`

### 3.2 生成的执行回放

执行命令：

```bash
python scripts/vnpy_signal_backtest.py --signal-name v5_top30_monthly --top-n 30
```

回放过程中自动完成了两件关键事情：

1. 从 `data/stock_daily.parquet` 自动补齐了 `research_lab/daily/` 缺失的 146 个股票日线 parquet
2. 自动写入并维护 `research_lab/contract.json`

这使得 vnpy alpha 回放引擎第一次能够对当前 Top-30 信号池做完整回放，而不是只在旧的 `research_lab/daily/` 子集股票上空跑。

---

## 4. 关键结果

### 4.1 vnpy 基线执行结果

为和研究脚本做苹果对苹果比较，本轮统一使用 `2025-07-01` 到 `2026-03-02` 的 7 个完整调仓期。

基线执行统计：

- 起始资金：`1,000,000`
- 结束资金：`1,209,698.14`
- 累计收益：`20.97%`
- 最大回撤：`-5.84%`
- Sharpe：`2.02`
- 总手续费：`16,146.86`
- 总成交金额：`10,764,575`
- 总成交笔数：`330`

对应文件：

- `research_lab/ml_output_v5/compare_baseline/v5_top30_monthly_vnpy_stats.json`
- `research_lab/ml_output_v5/compare_baseline/v5_top30_monthly_vnpy_daily.parquet`

### 4.2 三层收益口径对比

本轮把收益拆成三层来比较：

1. 研究口径：`factor_pipeline_v5.py` 里的原始月频 Top-30 回测结果
2. 真实市场路径口径：用同样的调仓日、同样的股票池，但用真实 `pct_chg` 日收益路径去滚动计算
3. vnpy 执行口径：带整数股、现金占用、手续费和真实换仓的回放结果

对比结果：

| 口径 | 累计收益 |
|---|---:|
| 研究口径 | `25.20%` |
| 真实市场路径口径 | `23.81%` |
| vnpy 基线执行口径 | `20.97%` |

---

## 5. 差异拆解

### 5.1 总体差异

根据 `research_execution_compare_summary.json`，差异可以拆成两段：

- 研究口径相对真实市场路径偏乐观：`1.3855%`
- 真实市场路径到 vnpy 执行再损失：`2.8446%`

也就是说，当前问题不是单一 bug，而是两个层次的叠加：

1. 研究回测方法与真实市场路径之间存在轻微乐观偏差
2. 真正执行时还会继续被成本和仓位约束拖累

### 5.2 执行层内部拖累

本轮用不同执行参数做了灵敏度拆分：

| 场景 | 累计收益 |
|---|---:|
| vnpy baseline | `20.9698%` |
| vnpy no commission | `22.6827%` |
| vnpy full cash + integer lot + commission | `21.9783%` |
| vnpy frictionless | `23.7757%` |

得到的结论：

- 手续费拖累约 `1.7129%`
- 现金留存 + `100` 股整数手约束拖累约 `1.0085%`

更重要的一点：

- 当手续费、现金占用和整数手约束全部去掉后，vnpy 的 `frictionless` 结果为 `23.7757%`
- 这和“真实市场路径口径”的 `23.8145%` 非常接近

这说明：

- vnpy 回放框架本身没有明显逻辑性偏差
- 当前主要差异来自执行摩擦，而不是引擎实现错误

### 5.3 分期差异

分期差异保存在：

- `research_lab/ml_output_v5/research_execution_period_compare.csv`

其中最明显的是前两期：

- `2025-07-01 -> 2025-08-01`
  - 研究口径：`10.13%`
  - 真实市场路径：`7.45%`
  - 单期偏差：`-2.68%`
- `2025-08-01 -> 2025-10-09`
  - 研究口径：`6.26%`
  - 真实市场路径：`5.16%`
  - 单期偏差：`-1.10%`

后续几期差异已经明显收敛。

这说明研究口径的乐观偏差并不是均匀分布的，前期影响更大。

---

## 6. 过程中发现并修复的问题

### 6.1 比较区间不一致

最初直接比较时，vnpy 回放结果包含了 `2026-03-02` 之后到 `2026-03-23` 的额外尾部区间，因此出现了看起来只有 `12.74%` 的结果。

修正后：

- 统一比较到 `2026-03-02`
- 基线执行结果恢复为 `20.97%`

### 6.2 `contract.json` 参数覆盖问题

最初回放脚本虽然支持通过命令行传入 `--long-rate/--short-rate`，但由于 `contract.json` 已经存在，旧配置并未被覆盖，导致灵敏度测试失真。

修正后：

- `scripts/vnpy_signal_backtest.py` 采用单次重建写入方式覆盖 `contract.json`

### 6.3 `contract.json` 并发损坏

在并行运行多组对比回放时，多个进程同时写同一个 `research_lab/contract.json`，导致 JSON 文件被写坏。

修正后：

- 不再逐条写入配置
- 改为单次写入完整配置
- 后续对比改为串行执行

### 6.4 环境依赖阻塞

当前机器环境下，以下依赖缺失会阻塞原始 vnpy alpha 入口：

- `alphalens`
- `talib`

修正后：

- 将这两个依赖改成可选依赖，只在真正需要时才报错

---

## 7. 本轮输出文件清单

### 7.1 代码文件

- `scripts/signal_generator.py`
- `scripts/vnpy_signal_backtest.py`
- `scripts/compare_research_execution.py`
- `vnpy/alpha/strategy/strategies/top_n_signal_strategy.py`

### 7.2 信号与回放文件

- `research_lab/signal/v5_top30_monthly.parquet`
- `research_lab/ml_output_v5/v5_top30_monthly_rebalance.csv`
- `research_lab/ml_output_v5/v5_top30_monthly_latest.csv`
- `research_lab/ml_output_v5/v5_top30_monthly_summary.json`
- `research_lab/ml_output_v5/compare_baseline/v5_top30_monthly_vnpy_stats.json`
- `research_lab/ml_output_v5/compare_baseline/v5_top30_monthly_vnpy_daily.parquet`

### 7.3 差异分析文件

- `research_lab/ml_output_v5/research_execution_compare_summary.json`
- `research_lab/ml_output_v5/research_execution_period_compare.csv`

---

## 8. 当前结论

本轮工作已经完成了“从研究到执行”的第一轮闭环验证。

可以确认的结论有三点：

1. 当前 v5 模型已经能够被稳定地桥接成 vnpy alpha 可执行信号
2. vnpy 回放结果与真实市场路径在去除执行摩擦后高度一致，说明执行框架基本可信
3. 当前研究收益和执行收益的主要差异，已经被清晰拆成了：
   - 研究口径的轻微乐观偏差
   - 执行层的手续费、现金留存和整数手约束

这意味着下一阶段不应该盲目继续加因子，而应该优先补齐真实交易约束。

---

## 9. 建议的下一步

建议顺序如下：

1. 在信号生成和执行回放中加入涨跌停、停牌过滤
2. 明确信号生效时点：收盘观测、次日开盘执行，或其他固定规则
3. 把“研究口径 vs 执行口径”对比流程并入主研究流程，成为每次迭代后的固定检查项
4. 在以上约束稳定后，再进入模拟盘阶段

如果后续继续推进，下一步最合适的工作不是模型迭代，而是“补真实交易约束并再次对齐”。
