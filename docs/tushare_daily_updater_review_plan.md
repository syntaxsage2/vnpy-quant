# Tushare Daily Updater 复核与下一步计划

> 版本 1.0 - 2026-03-25
> 复核对象：`docs/tushare_daily_updater_report.md`
> 对照代码：`scripts/tushare_daily_updater.py`、`scripts/paper_trade_runner.py`、`scripts/paper_trade_prepare.py`、`scripts/factor_pipeline_v5.py`

## 1. 结论先说

当前这套 Tushare 接入，已经把“每日 EOD 数据补到本地 parquet”这件事做出了一个可用雏形。

但它还不能直接下结论为“已经满足模拟盘接入”。

更准确的判断应该是：

1. **执行层的日线补数逻辑基本成立**
2. **研究层的大部分输入已经能补，但中信行业这条链路还没有真正闭环**
3. **当前报告把 EOD 更新、收盘后流程、T+1 开盘执行这三件事混在了一起**
4. **脚本还不具备“可以放心挂自动任务”的失败保护能力**

所以，下一步不应该继续加新功能，而应该先把“数据更新器是否可靠、调度时序是否正确、失败时会不会静默写坏数据”这三个问题收口。

## 2. 这份报告里哪些判断是成立的

下面这些结论，结合当前代码和本地数据，基本成立：

1. `stock_daily.parquet` 的字段覆盖方向是对的，`paper_trade_execute.py` 所需的 `open/close/up_limit/down_limit`，以及 `factor_pipeline_v5.py` 所需的大部分研究字段，脚本都在尝试补齐
2. `index_daily/000852.SH.parquet` 的更新思路也对，核心是 `index_daily + index_weight`
3. `report_rc_daily.parquet` 这条研究数据链路已经接上，研究侧不再完全依赖离线卖家包
4. 脚本支持同一天重复运行后按主键去重，方向上是幂等的

换句话说，Claude 这次不是“空写报告”，是已经把主要数据通道接到了项目现有数据契约上。

## 3. 主要问题

### 3.1 高优先级：报告把收盘后流程和 T+1 开盘执行写混了

`docs/tushare_daily_updater_report.md` 里写的是：

- `17:00` 先跑 `tushare_daily_updater.py`
- `17:05` 再跑 `paper_trade_runner.py`
- runner 会同时 `prepare / execute / mark_to_market / reconcile`

这和项目当前真实实现不一致。

对照代码：

- `paper_trade_runner.py` 在 `close` phase 只会跑 `mark_to_market -> reconcile -> prepare`
- `execute` phase 是单独在次日开盘后跑的，不会在收盘后一起跑
- `paper_trade_data_requirements.md` 也明确写了：如果数据源只能在收盘后提供完整日线，那么它**不能**支持当前定义下的 `T 日收盘观察 -> T+1 开盘成交`

因此，当前报告第 7.4 节的“每日流程”是错误的操作手册，不适合直接照着上线。

正确理解应该是：

1. **T 日收盘后**：更新 EOD 数据、必要时重跑研究和 `rebalance.csv`
2. **T 日收盘后**：runner 跑 `close`，完成当日盯市和对账，并在 `rebalance.csv` 已经更新的前提下 `prepare` 下一次计划
3. **T+1 开盘后**：runner 跑 `execute`，按 `pending_plan` 和执行日行情模拟成交

### 3.2 高优先级：更新脚本现在不是 fail-closed，而是 fail-open

当前 `tushare_daily_updater.py` 的危险点不是“会报错”，而是“有些接口失败时仍然继续写数据，并且最终进程可能返回成功”。

具体表现：

1. `stk_limit`、`daily_basic`、`adj_factor`、`bak_daily` 失败时，脚本只是打印 `WARN`，然后继续合并和写入
2. `validate_update()` 虽然会返回 `True/False`，但 `main()` 没有根据返回值退出非零状态
3. 这意味着未来挂任务计划程序后，外部调度器可能看到的是“任务成功”，但本地 parquet 其实已经被写入了部分缺字段的数据

这类问题比“直接报错退出”更危险，因为它会制造静默脏数据。

### 3.3 高优先级：凭据被硬编码进脚本和报告

当前仓库里：

1. `scripts/tushare_daily_updater.py` 直接写死了 Tushare Token 和转接 API Key
2. `docs/tushare_daily_updater_report.md` 也把凭据明文写出来了

这在私有仓库里短期能跑，但从工程和安全角度都不合格。

后面只要仓库外泄、截图外发或多人协作，这两个凭据就需要整体轮换。

### 3.4 中优先级：`append_to_parquet()` 的 schema 处理会静默删列

当前实现里，如果新旧列类型不兼容，且新数据无法 cast 到旧类型，脚本会直接：

1. 从旧数据里删除这列
2. 再继续拼接

这意味着 schema 不匹配时，代码选择的是“继续写”，而不是“停止并报警”。

这对于 `con_codes`、`weights` 这类复杂列尤其危险，因为一旦类型漂移，历史列有可能被静默丢掉。

另外，当前实现实际是“读整个旧 parquet -> 拼接 -> 再整体写回”，并不是报告里写的“不会每次重写整个 parquet 文件”。

所以这里存在两个问题：

1. 报告对实现鲁棒性的描述偏乐观
2. 大文件直接原地重写，后续挂自动任务时需要补原子写保护

### 3.5 中优先级：当前验证范围小于报告结论

报告里给人的感觉是“5 类数据都已经验证完毕”。

但脚本里的 `validate_update()` 实际只严格检查了：

1. `stock_daily.parquet`
2. `index_daily/000852.SH.parquet`

它没有真正验证：

1. `report_rc_daily.parquet` 当天是否更新成功
2. `ci_l1_daily.parquet` 是否新鲜
3. 研究侧需要的 `high/low` 等字段是否完整
4. 执行层关键字段是否做到“零缺失”，而不是只要求空值率小于 `10%`

对执行层来说，`open/up_limit/down_limit` 只要漏一小部分股票，就足以让当天的模拟成交失真，所以这里不能用宽松阈值糊过去。

### 3.6 中优先级：`index_weight` 回退逻辑对“补历史缺口”不安全

当前回退逻辑是在 `index_weight` 当天拿不到数据时，直接从 parquet 里取“最近一个有值的 `con_codes`”。

如果脚本永远只按时间顺序向前日更，这个问题不大。

但只要未来出现下面两种场景之一，就可能引入前视偏差：

1. 回补历史缺口
2. 重跑旧日期

因为当前代码没有把 fallback 限制为“只允许取 `<= trade_date` 的最近有效成分”，而是取整个文件里最新的一条有效记录。

### 3.7 中优先级：中信行业仍然没有闭环，而且研究侧会静默降级

`ci_l1_daily.parquet` 这条链路当前仍依赖外部周更数据或更高积分接口。

更关键的是：

- `factor_pipeline_v5.py` 在行业映射缺失时，会把行业填成 `Unknown`

这意味着研究流程不会立刻报错，而是会“继续跑，但行业信息变差”。

这不是致命 bug，但它会让策略质量悄悄漂移，后面很难排查。

## 4. 补充观察

基于当前仓库本地数据快照，再补两点：

1. 报告第 8 节的“数据文件现状”已经有点滞后，当前本地 `report_rc_daily.parquet` 已经到 `2026-03-24`，`ci_l1_daily.parquet` 也不止报告里写的 `2026-01-09`
2. 这说明当前数据状态在变化，但报告没有自动生成，所以它更适合作为阶段性说明，不适合作为长期真相源

## 5. 推荐的下一步计划

下面是我建议的执行顺序，按优先级排。

### Phase A：先把 updater 做成“可安全调度”

这是最先要做的，不然还不能放心挂自动任务。

目标：

1. 接口失败时不再静默写入不完整数据
2. 验证失败时进程明确返回非零退出码
3. 写 parquet 时具备最小原子性，避免中途打断写坏文件
4. Token / API Key 从代码里移出，改为环境变量或本地配置文件

完成标准：

1. 任意一个执行层关键接口失败时，当天更新任务直接失败
2. 外部调度器可以只看退出码判断成败
3. 仓库里不再出现明文凭据

### Phase B：把“每日流程”重新定义清楚

这一步是文档和调度层收口。

目标：

1. 把收盘后流程和次日开盘流程彻底拆开
2. 明确“普通交易日”和“调仓观察日”的差异
3. 给出一份可以直接挂任务计划程序的正确时序

建议时序：

1. **普通交易日收盘后**
   - 跑 `tushare_daily_updater.py`
   - 跑 `paper_trade_runner.py --phase close`
2. **调仓观察日收盘后**
   - 跑 `tushare_daily_updater.py`
   - 跑 `factor_pipeline_v5.py`
   - 跑 `signal_generator.py`
   - 跑 `paper_trade_runner.py --phase close`
3. **次日开盘后**
   - 跑 `paper_trade_runner.py --phase execute`

注意：

- 如果未来没有接入早盘可用的数据源，那么这里的 `execute` 只能做“事后按开盘价回放”，不能叫真正意义上的当日模拟执行

### Phase C：补齐研究层剩余缺口

这一步决定的是“能不能持续重新选股”，不是“账户能不能继续记账”。

目标：

1. 明确 `ci_l1_daily.parquet` 的最终方案
2. 明确 `index_weight` 延迟时的研究口径
3. 明确 `report_rc_daily.parquet` 的去重主键是否足够保守

我建议二选一：

1. 继续坚持中信一级行业，那就把外部周更合并流程标准化
2. 直接切到你能稳定日更的行业分类体系，避免策略运行时长期 `Unknown`

### Phase D：补测试，而不是先补更多功能

这一步非常关键，因为当前最缺的是“自动化验证”，不是“再多几个 CLI 参数”。

优先测试项：

1. `tushare_daily_updater.py` 的接口失败场景
2. schema 漂移场景
3. 非交易日场景
4. 调仓观察日完整链路
5. `index_weight` fallback 只取 `<= trade_date` 最近有效值

完成后，才适合继续做：

1. `--from/--to` 批量补数
2. 转接 API 自动降级
3. Windows 自动调度脚本

## 6. 我建议你现在怎么判断“能不能进入下一阶段”

判断标准不要看“能不能跑通一次”，而要看下面 3 个条件是否同时满足：

1. **更新失败时会不会明确失败，而不是静默继续**
2. **日终流程和次日开盘流程是否已经有正确时序**
3. **研究层缺失时，系统是明确报警，还是悄悄退化**

如果这 3 个点没收口，我不建议直接把它当成“已完成的模拟盘数据接入”。

## 7. 一句话建议

下一步最值得做的不是继续扩展接口，而是先把 **失败保护、正确调度、研究层缺口策略** 这三件事定死。

这三件事做完，Tushare 接入才算从“能跑”进入“能托管”。
