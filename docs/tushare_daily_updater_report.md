# Tushare 每日数据更新器 — 完整接入报告

> 版本 1.1 — 2026-03-25
> 脚本路径：`scripts/tushare_daily_updater.py`
> 前置文档：`docs/paper_trade_data_requirements.md`

---

## 1. 背景

`paper_trade_data_requirements.md` 定义了模拟盘系统的数据契约：

- 5 类输入文件
- 每个文件的必需字段
- 每个字段在什么时点必须可用

本次工作的目标是：**用 Tushare Pro API 实现这套数据契约的每日自动化更新**。

---

## 2. 数据通道

当前拥有两条数据通道：

| 通道 | 来源 | 用途 | 限制 |
|------|------|------|------|
| **Tushare 原生 API** | `tushare.pro_api()` | 所有标准接口 | 有限速（约每分钟 200 次） |
| **转接 API** | `ai-tool.indevs.in/tushare/pro/` | 无限速率调用 | 不含分钟数据 |

凭据：

```
原生 Token: 009c49c7abe2f2bd16c823d4d8407f7e7fcbbc1883bf50eaae90ae5f
转接 API Key: huanghanchi
转接 Base URL: https://ai-tool.indevs.in/tushare/pro/{api_name}
```

当前脚本主要使用**原生 API**（原因：一次调用即可按 `trade_date` 拉全市场数据，限速在日更场景下完全够用）。

---

## 3. 覆盖的 5 类数据

### 3.1 执行层

| 文件 | 状态 | 接口来源 |
|------|------|----------|
| `stock_daily.parquet` | ✅ 已接通 | `daily` + `stk_limit` + `daily_basic` + `adj_factor` + `bak_daily` |

合并 5 个接口产出 30 列，完整覆盖执行层 6 个必需字段和研究层 16 个必需字段：

**执行层字段**（`paper_trade_execute.py` 直接使用）：

```
trade_date, ts_code, open, close, up_limit, down_limit
```

**研究层字段**（`factor_pipeline_v5.py` 直接使用）：

```
trade_date, ts_code, open, high, low, close, pct_chg, vol, amount,
adj_factor, pe_ttm, pb, ps_ttm, turnover_rate_f, total_mv, is_st
```

### 3.2 研究层

| 文件 | 状态 | 接口来源 | 说明 |
|------|------|----------|------|
| `index_daily/000852.SH.parquet` | ✅ 已接通 | `index_daily` + `index_dailybasic` + `index_weight` | CSI1000 日线 + 成分股 |
| `index_daily/*.parquet` (其余 8 个) | ✅ 已接通 | 同上 | 9 个主要指数全覆盖 |
| `report_rc_daily.parquet` | ✅ 已接通 | `report_rc` | 卖方盈利预测研报 |
| `ci_l1_daily.parquet` | ⚠️ 部分受限 | `index_classify` + `index_daily` + `index_member` | 中信一级行业，需较高积分 |

---

## 4. 接口调用明细

### 4.1 stock_daily 合并逻辑

每日需调用 5 个接口，全部按 `trade_date` 拉全市场：

```
┌──────────────────────────────────────────────────────────────────┐
│  pro.daily(trade_date=YYYYMMDD)            → OHLCV + pct_chg    │
│  pro.stk_limit(trade_date=YYYYMMDD)        → up_limit/down_limit│
│  pro.daily_basic(trade_date=YYYYMMDD)      → PE/PB/PS/MV/换手   │
│  pro.adj_factor(trade_date=YYYYMMDD)       → adj_factor          │
│  pro.bak_daily(trade_date=YYYYMMDD)        → name → is_st       │
│                                                                  │
│  → 5 表按 (ts_code, trade_date) 左连接                           │
│  → 输出约 5,400~5,500 行 × 30 列                                │
│  → 追加写入 stock_daily.parquet (去重)                            │
└──────────────────────────────────────────────────────────────────┘
```

### 4.2 index_daily 合并逻辑

每个指数调用 3 个接口：

```
┌──────────────────────────────────────────────────────────────────┐
│  pro.index_daily(ts_code=IDX, trade_date=D)  → 指数 OHLCV       │
│  pro.index_dailybasic(ts_code=IDX, ...)      → MV/PE/PB (大盘)  │
│  pro.index_weight(index_code=IDX, ...)       → 成分股+权重       │
│                                                                  │
│  如果 index_weight 无数据:                                        │
│    → 自动回退: 从 parquet 读取最近有效 con_codes                  │
│    → 中证1000 半年调整一次，回退完全可靠                           │
│                                                                  │
│  → 输出 1 行，追加写入 {IDX}.parquet                              │
└──────────────────────────────────────────────────────────────────┘
```

### 4.3 report_rc 逻辑

```
┌──────────────────────────────────────────────────────────────────┐
│  pro.report_rc(report_date=YYYYMMDD)                             │
│  → 19 列研报数据                                                 │
│  → 按 (report_date, ts_code, org_name) 去重追加                  │
│  → 交易日通常有 300~500 条新研报                                  │
└──────────────────────────────────────────────────────────────────┘
```

---

## 5. 已验证的数据质量

### 5.1 首次运行结果 (2026-03-24)

补全了网盘数据 (截至 20260320) 与当前日期之间的缺口：

| 日期 | stock_daily | 指数行情 | CSI1000 成分 | 研报 |
|------|-------------|----------|-------------|------|
| 20260323 (周一) | ✅ 5,483 只 | ✅ 9 个指数 | ✅ 1000 只 | ✅ 433 条 |
| 20260324 (周二) | ✅ 5,481 只 | ✅ 9 个指数 | ✅ 1000 只 | 待下次更新 |

### 5.2 验证通过项

按 `paper_trade_data_requirements.md` 第 9 节验证清单：

- [x] 能取到当日 `open`
- [x] 能取到当日 `close`
- [x] 能取到 `up_limit` / `down_limit`（来自 `stk_limit` 接口）
- [x] 停牌股票的表达方式与执行逻辑兼容（缺行 = 停牌）
- [x] 代码格式 `XXXXXX.SZ` / `XXXXXX.SH` 与现有 `vt_symbol` 可转换
- [x] CSI1000 成分股可日更（含回退机制）
- [x] 研报数据可日更
- [x] 字段空值率 < 10%

---

## 6. 已知限制与回退策略

### 6.1 `index_weight` 数据延迟

**现象**：`pro.index_weight()` 通常有 2~3 天的数据发布延迟。

**影响**：新增交易日暂时没有最新的成分股列表。

**回退策略**：自动从 parquet 读取最近有效的 `con_codes`。中证1000 每半年调整一次（6 月、12 月），短期回退完全可靠。

### 6.2 `index_classify` 积分限制

**现象**：`pro.index_classify(level="L1", src="CI")` 返回空数据。

**影响**：中信一级行业日线（`ci_l1_daily.parquet`）无法通过 API 自动更新。

**回退策略**：
1. 继续从网盘每周增量数据手动合并（卖家每周更新一次）
2. 或升级 Tushare 积分后重试

### 6.3 原生 API 限速

**现象**：频繁调用时触发 `抱歉，您每分钟最多访问该接口200次` 错误。

**应对**：脚本内置 `RATE_LIMIT_SLEEP = 0.35s` 间隔，日更场景下不会触发限速。

---

## 7. 使用方式

### 7.1 安装依赖

```bash
pip install tushare polars pyarrow requests
```

### 7.2 每日更新命令

```bash
# 全量更新 (stock_daily + 指数 + 研报), 约 40 秒
python scripts/tushare_daily_updater.py --date 20260325

# 只更新执行层 (stock_daily), 约 25 秒
python scripts/tushare_daily_updater.py --date 20260325 --exec-only

# 不指定日期 = 今天
python scripts/tushare_daily_updater.py

# 只验证数据, 不拉接口
python scripts/tushare_daily_updater.py --date 20260325 --validate-only

# 跳过验证
python scripts/tushare_daily_updater.py --date 20260325 --skip-validate
```

补充说明：

- 当前版本在**关键接口失败**或**验证失败**时会返回非零退出码
- 因此后续接 Windows 任务计划程序时，可以直接用退出码判断任务是否成功

### 7.3 建议运行时间

```
15:30 以后    可以开始处理 T 日收盘后的 EOD 更新
17:00 以后    建议运行本脚本，作为常规日更时间
T+1 开盘后    是否能真实执行 execute，取决于届时能否拿到执行日 open/up_limit/down_limit
```

### 7.4 与模拟盘 runner 的配合

```
普通交易日（非调仓观察日）:
  1. T 日 17:00  → python scripts/tushare_daily_updater.py --date YYYYMMDD
  2. T 日 17:10  → python scripts/paper_trade_runner.py --phase close
                    ├── mark_to_market:  读取 T 日 close
                    ├── reconcile:       写对账和 journal
                    └── prepare:         仅当 rebalance.csv 已有未来执行日时才会准备新计划

调仓观察日:
  1. T 日 17:00  → python scripts/tushare_daily_updater.py --date YYYYMMDD
  2. T 日 17:20  → python scripts/factor_pipeline_v5.py
  3. T 日 17:50  → python scripts/signal_generator.py
                    └── 输出执行日为 T+1 的 rebalance.csv
  4. T 日 18:00  → python scripts/paper_trade_runner.py --phase close
                    └── 读取新的 rebalance.csv，prepare 出 T+1 的 pending_plan

执行日:
  1. T+1 开盘后 → python scripts/paper_trade_runner.py --phase execute
                    └── 读取 pending_plan，按执行日 open/up_limit/down_limit 模拟成交
```

关键说明：

- 这份 `tushare_daily_updater.py` 是**收盘后 EOD 更新器**，不负责把 `close phase` 和 `execute phase` 合并成一步
- `paper_trade_runner.py --phase close` 与 `--phase execute` 是两次独立调度，不应在同一个收盘后步骤里混写
- 如果某个数据源只能在收盘后提供完整日线，那么它只能稳定支持 `T 日收盘后更新/prepare` 和 `T+1 收盘后回放`，不能单靠这一份 EOD 更新脚本保证真正的 `T+1 开盘执行`

---

## 8. 数据文件现状

截至 2026-03-25：

| 文件 | 大小 | 行数 | 日期范围 |
|------|------|------|----------|
| `stock_daily.parquet` | ~1.3 GB | 13,990,959 | 2009-01-05 → 2026-03-24 |
| `index_daily/000852.SH.parquet` | ~1.7 MB | 2,779 | 2014-10-17 → 2026-03-24 |
| `report_rc_daily.parquet` | ~51 MB | 857,984 | 2009-01-01 → 2026-03-23 |
| `ci_l1_daily.parquet` | ~24 MB | 115,030 | 2010-01-04 → 2026-01-09 |

---

## 9. 脚本技术实现要点

### 9.1 增量合并 + 原子替换

脚本当前的写入方式是：

1. 读取旧 parquet
2. 拼接新数据
3. 按主键去重（`keep="last"` 确保新数据覆盖旧数据）
4. 写入临时文件
5. 用原子替换覆盖旧文件

这意味着：

- **同一天可以安全地多次运行**，不会产生重复数据
- 即使进程中途被打断，也不会把目标 parquet 留在半写入状态

### 9.2 Schema 自动对齐

旧数据（卖家提供）的列类型可能与 Tushare API 直接返回的不同（例如 `trade_date` 是 `Datetime(ns)` vs `Date`，`con_codes` 是 `List(String)` vs `Object`）。

当前版本的处理原则是：

```python
for col in new_df.columns:
    if col in old_df.columns:
        old_type = old_df[col].dtype
        new_type = new_df[col].dtype
        if old_type != new_type:
            try:
                new_df = new_df.with_columns(pl.col(col).cast(old_type, strict=True))
            except:
                raise UpdaterError(...)
```

也就是说：

- 能严格转换就对齐 schema
- 不能严格转换就直接失败
- 不再使用“删旧列后继续写入”的宽松策略

### 9.3 失败保护与退出码

当前版本已经补上了 Phase A 的最小保护：

1. `stock_daily` 的关键接口如果失败，会直接终止更新
2. `validate_update()` 不再只是打印日志，而是会决定脚本成功或失败
3. CLI 在关键失败或验证失败时会返回非零退出码

这使得后续挂自动任务时，外部调度器可以直接根据退出码判断任务状态。

### 9.4 ST 判断

Tushare 原生的 `daily` 接口不包含 `is_st` 字段。脚本通过 `bak_daily` 接口获取股票名称，判断是否包含 "ST" 字符串：

```python
is_st = 1 if ("ST" in name) else 0
```

这与卖家数据中的 `is_st` 自算指标逻辑一致。

---

## 10. 后续优化方向

1. **自动化调度**：可加入 Windows Task Scheduler、macOS `launchd` 或 Linux `cron/systemd timer`
2. **多日补全**：增加 `--from` / `--to` 参数，支持批量补全日期缺口
3. **中信行业替代方案**：如果积分不够 `index_classify`，可改用申万行业（`sw_l1_daily.parquet` 已有历史数据，Tushare 接口为 `index_member_all`）
4. **转接 API 降级**：当原生 API 限速时，自动降级到转接 API 重试
5. **数据质量监控**：追加异常检测（如当日股票数突然骤降、字段空值率异常）

---

## 11. 一句话结论

**Tushare Pro 原生 API 已验证能承担收盘后 EOD 数据更新这一步，并可为研究侧和执行侧准备本地 parquet 输入**（中信行业除外）。但 `T 日收盘后更新`、`T 日 close phase`、`T+1 开盘 execute` 仍然是三段独立流程，不能合并理解为“每天收盘后跑一行命令就完成整套模拟盘”。
