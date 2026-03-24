# Paper Trade Runner 使用说明

> 版本 1.0 - 2026-03-24

## 1. 目的

`paper_trade_runner.py` 是 Phase 5 模拟盘的统一入口。

它不重新实现交易逻辑，只负责根据当前状态调用下面几步：

1. `paper_trade_prepare.py`
2. `paper_trade_execute.py`
3. `paper_trade_mark_to_market.py`
4. `paper_trade_reconcile.py`

它的核心价值是：

- 防止同一天重复执行
- 把开盘和收盘流程收敛成一个入口
- 便于后续接 Windows 任务计划程序

## 2. 当前支持的 phase

### `execute`

用于开盘后。

会检查：

- `latest_state.json` 是否存在 `pending_plan`
- `pending_plan.execution_date` 是否等于今天
- `pending_plan.status` 是否还是 `prepared`

只有都满足时才会真正执行模拟成交。

如果当天已经执行过，再次触发会自动跳过。

### `close`

用于收盘后。

会按顺序尝试：

1. `mark_to_market`
2. `reconcile`
3. `prepare`

其中：

- `mark_to_market` 负责把持仓更新到收盘价
- `reconcile` 负责生成对账结果和 `journal`
- `prepare` 负责在发现新的未来调仓日时，生成下一次开盘计划

### `auto`

自动根据当前时间选择阶段：

- 中午 12:00 之前：视为 `execute`
- 中午 12:00 之后：视为 `close`

为了可控，正式挂任务时仍建议明确传 `--phase execute` 或 `--phase close`。

## 3. 最常用命令

### 开盘后执行

```bash
python scripts/paper_trade_runner.py --signal-name v5_top30_monthly_v4a --phase execute
```

### 收盘后盯市、对账、准备下一次计划

```bash
python scripts/paper_trade_runner.py --signal-name v5_top30_monthly_v4a --phase close
```

### 自动判断阶段

```bash
python scripts/paper_trade_runner.py --signal-name v5_top30_monthly_v4a --phase auto
```

## 4. 建议调度方式

Windows 上建议用“任务计划程序”，而不是 PM2。

推荐先用两个任务：

1. `09:35`

```bash
python scripts/paper_trade_runner.py --signal-name v5_top30_monthly_v4a --phase execute
```

2. `15:30`

```bash
python scripts/paper_trade_runner.py --signal-name v5_top30_monthly_v4a --phase close
```

这样已经足够覆盖当前月频策略。

## 5. 为什么只需要挂 runner

因为外部调度器不需要理解交易状态。

调度器只需要“按时间叫醒 runner”，runner 自己判断：

- 今天有没有待执行计划
- 今天是不是已经执行过
- 今天收盘后是不是已经盯市过
- 当前是否出现新的未来调仓日，需要提前准备

所以后续正式自动化时，外部只需要定时调用一个脚本：

`scripts/paper_trade_runner.py`

## 6. 当前限制

当前 runner 已经能把 Phase 5 最小闭环跑通，但还要注意两点：

1. 上游数据更新和信号生成仍然要先保证产出

`prepare` 是否能生成新计划，取决于 `rebalance.csv` 是否已经更新到新的未来执行日。

2. 当前策略是月频，不是日内策略

大多数交易日：

- 开盘不会有新成交
- 收盘只是更新净值和写 journal

这是正常现象，不是 runner 没工作。
