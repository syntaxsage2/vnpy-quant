# AI 接手项目阅读顺序

> 版本 1.0 - 2026-03-25
> 目的：让新的 AI 实例在最短时间内建立对项目的正确全局认知

## 1. 如果只看一份

优先看：

1. `docs/handoff_report.md`

原因：

- 这是当前最接近“项目总入口”的文档
- 能最快建立策略演化、目录结构、关键脚本、核心数据文件的全局认知

## 2. 推荐完整阅读顺序

建议按下面顺序读：

1. `README.md`
   - 先看项目结构、核心脚本、快速运行方式

2. `docs/handoff_report.md`
   - 建立项目全局背景，这是最值得先吃透的一份

3. `docs/execution_spec.md`
   - 理解最关键的交易规则，尤其是 `T 日观察 -> T+1 开盘执行`

4. `docs/phase4_trading_constraints_report.md`
   - 理解研究收益和执行收益为什么会有差异，以及执行约束是怎么补进去的

5. `docs/phase5_paper_trading_workflow.md`
   - 理解模拟盘最小闭环

6. `docs/paper_trade_runner_usage.md`
   - 理解实际运行入口和调度方式

7. `docs/paper_trade_data_requirements.md`
   - 理解 runner 和研究侧分别依赖哪些数据文件

8. `docs/tushare_daily_updater_report.md`
   - 理解收盘后 EOD 数据更新流程

9. `docs/tushare_daily_updater_review_plan.md`
   - 理解 updater 的风险点、Phase A/Phase B 收口逻辑，以及后续工作重点

10. `docs/mac_paper_trade_deployment_report.md`
    - 如果当前机器是 Mac，这份是最重要的落地文档之一

## 3. 阅读时的重点问题

新的 AI 在阅读这些文档时，应该优先回答清楚下面几个问题：

1. 这个项目当前到底处在“研究阶段”还是“模拟盘阶段”
2. 当前定义下的模拟盘，到底是不是实时事件驱动系统
3. `T 日收盘后更新`、`T 日 close phase`、`T+1 开盘 execute` 三步如何衔接
4. 执行层和研究层分别依赖哪些文件
5. 当前哪些脚本已经跨平台，哪些历史脚本还保留旧路径

## 4. 不建议一开始就深挖的内容

下面这些内容不是第一轮阅读重点：

1. `factor_pipeline_v1/v2/v3/v4`
2. `download_csi1000.py`
3. `download_enhanced.py`
4. `walk_forward_v5.py`

原因：

- 它们更多是历史迭代或辅助研究脚本
- 对当前“每日研究 + 模拟盘执行”的最小闭环不是第一优先级

## 5. 一句话建议

先用 `README.md + handoff_report.md + execution_spec.md` 建立全局认知，再读 `Phase 4 / Phase 5 / data requirements / updater / Mac deployment`，这样最快进入有效上下文。
