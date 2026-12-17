# 分级台 · 企业数据分类分级 Agent

审核员拿到一份 Excel，怎么判断哪些资料可以公开，哪些要限制访问？分级台会整理原表、查企业制度和同一知识库的历史案例，把需要人拍板的记录单独列出来。人确认后，系统按原资产编号导出结果。

[运行与安装](../tag-loop-mvp/README.md) · [使用说明](../tag-loop-mvp/docs/分级台使用说明.md) · [CRM 演示文件](../tag-loop-mvp/examples/retail-crm-demo/) · [源码](../tag-loop-mvp/src/)

## 一条申报成「运营统计」的回访备注

演示表的第 4 条记录申报为运营统计，扫描样本里却有邮箱地址。助手标出冲突，并把它放进逐条核对列表。机器建议 L4，审核员核实用途后，按演示制度第三条改为电子邮箱、L3 敏感。导出表保留了机器建议、人工结论、审核人和改判理由。

![分级台从四条 CRM 样本中挑出两条需要逐条核对的记录](./images/agent-review.png)

同一批的客服电话需要同时满足「已批准」和「已公示」。表格里没写，助手就分开问。审核员可以选「不确定」，留到逐条核对时再查。

![客服热线分开核对批准和公示两个条件](./images/agent-questions.png)

这次用虚构的 CRM 数据走完了 4 条记录，其中 2 条逐条核对，2 条批量确认。这个例子演示了如何处理例外情况，实际能节省多少时间还需要用企业自己的清单测量。

## Agent 能做哪些决定

| 场景 | 系统怎样处理 | 实现 |
| --- | --- | --- |
| 表格没写清用途、部门或共享范围 | 按相同情况分组提问，允许单独填写例外项 | [批量助手](../tag-loop-mvp/src/batch_agent.py) |
| 需要进一步查证 | LangGraph 安排查证步骤，本地千问从可用工具中选择第一步，可查相似案例、换关键词查制度或用行业模型核对。最多追加两步 | [流程控制](../tag-loop-mvp/src/investigation_graph.py) · [工具实现](../tag-loop-mvp/src/investigation.py) |
| 模型离线或信息相互矛盾 | 模型无法选工具时按预设顺序查证。缺依据、存在冲突或风险高的记录交给人核对 | [条件检查](../tag-loop-mvp/src/investigation_evidence.py) |
| 审核与导出 | 服务端再次检查制度版本和批量确认条件，有未保存修改的记录从勾选范围中排除 | [业务接口](../tag-loop-mvp/src/app.py) · [审核页面逻辑](../tag-loop-mvp/frontend/src/composables/useReview.js) |

## 在本地试用

进入 `tag-loop-mvp/`，按[环境和启动说明](../tag-loop-mvp/README.md#环境和启动)配置依赖。模型权重和本地数据库不随仓库分发。在开发模式下，按 [CRM 演示说明](../tag-loop-mvp/examples/retail-crm-demo/README.md) 准备制度和规则，勾选「AI 分级助手」，再上传 `07-企业原表导入示例.xlsx`。

业务接口使用 FastAPI 和 SQLite，页面使用 Vue 3。模型服务独立运行。可在[工程说明](../tag-loop-mvp/docs/工程结构与修改验证.md)查看各模块和测试命令。
