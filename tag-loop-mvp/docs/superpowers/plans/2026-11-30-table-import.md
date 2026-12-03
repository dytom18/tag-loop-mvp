# 原表导入 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 企业上传原有 .xlsx/CSV，确认对应列及缺项后直接进入现有分级审核。

**Architecture:** 独立纯解析模块负责读取、自动对应、校验和预览；Flask分别提供无副作用预览和重新校验后的确认接口；前端使用现有样式的分步弹层，复用现有批次处理。

**Tech Stack:** Flask、原生 JavaScript/CSS、openpyxl 3.1.5、unittest、Node test、Playwright。

**Spec:** ../specs/2026-11-30-table-import-design.md

## Global Constraints

- 保留现有未提交工作，继续当前 codex/pilot-delivery 功能分支；任何测试写入均在隔离临时库，修改前另存涉及文件快照。
- 不训练、不改正式数据库与权重、不生成或覆盖 dist 中现有 ZIP、不提交 Git。
- 新入口只新增预览/确认，保留旧 CSV API；缺少业务元数据可逐条审核，不允许直接批量确认或沿用。
- 接口、字段和限制严格采用 Spec。文本均用清楚的中文，复用界面样式，无额外前端依赖。

## Review Focus

- 原表重复列名、多个编号候选：显示并要求选择，不能默默串列。
- Excel前导零、公式、长数值：保留可确定的编号，不能伪造或执行公式。
- 预览/取消不写库；确认非法映射或换文件必须重新校验。
- 用户切换知识库、换文件和请求乱序：旧预览和确认不能进入新目标库。
- 缺少用途等业务字段：保留缺项，不能批量确认或沿用；不影响旧规范CRM两期。

### Task 1: 原表解析和校验（独立模块）

**Files:** Create src/table_import.py, tests/test_table_import.py。

**Interfaces:** 实现 Spec 的 prepare_import；只返回字符串/数字/列表/字典，不写库或调用模型。

- [ ] 先写并运行解析、坏行、前导零、公式、默认值、歧义和限额测试，确认失败。
- [ ] 实现 .xlsx/CSV、多工作表/表头行、对应建议与全行校验。
- [ ] 跑模块测试并记录通过输出。

### Task 2: API与审核边界（主代理）

**Files:** Modify src/app.py, src/asset_governance.py, ops/requirements/requirements.txt, ops/requirements/requirements-pilot.lock, tools/build_pilot_release.py；Create tests/test_table_import_api.py。

- [ ] 先测预览无写入、确认重新校验、知识库制度、整批隔离及缺项不能批量/沿用。
- [ ] 接入 prepare_import；复用 import_policy_batch 和 schedule_policy_batch，不改变旧接口。
- [ ] 现有治理代码增加缺项时批量/沿用限制；新增模块列入未来打包清单，但不打包。
- [ ] 增加开发和锁定依赖，跑API和旧CRM相关回归。

### Task 3: 上传预览页面（独立前端）

**Files:** Modify static/app.js, static/index.html, static/styles.css；Create tests/test_import_ui.js。

- [ ] 先测过期预览不能覆盖新文件/新库、取消无确认请求、显示缺项并阻止无效确认。
- [ ] 实现同页导入弹层：选表头/工作表、确认对应、整批共用值、十行预览、错误/提醒、确认按钮；API遵循Spec。
- [ ] importPolicyCsv 入口先开预览，确认成功后复用现有进入审核与等待任务流程。
- [ ] 仍可使用原模板，面向用户文案由“上传CSV”改为“上传表格”，不改实验训练入口。
- [ ] 跑Node测试和语法检查。

### Task 4: 整体验收与使用说明（主代理+独立复查）

**Files:** Modify README.md, docs/分级台使用说明.md；Create/extend tools 的浏览器验收脚本。

- [ ] 新建临时试点数据目录，使用真实浏览器验证中文列Excel、修正对应、缺项、取消与审核导出；复测旧CRM两期。
- [ ] 跑Python全回归、Node回归、pip check、差异检查，独立复查明确问题并修复。
- [ ] 修正文档并保存验收证据；核对业务数据库、模型与旧ZIP指纹未变。
