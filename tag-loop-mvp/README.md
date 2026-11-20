# 打标循环 MVP

面向企业数据分类分级的本地工作台。导入资产 CSV 后，系统在所选企业知识库中检索制度并给出分级建议，审核员确认或改判，再导出可按资产 ID 回填的结果。

全部推理和训练都在本地完成，不调用云端大模型，不需要 API Key。

## 项目目录

从项目根目录双击 [start.bat](start.bat) 启动工作台，用 [stop.bat](stop.bat) 停止主服务。企业演示可直接打开[演示讲稿](docs/enterprise-demo/演示讲稿.md)、[技术架构图](docs/enterprise-demo/技术架构图.png)和 [20 条样本 CSV](examples/manual_20261116/spot_check_20.csv)。

| 目录 | 内容 |
| --- | --- |
| [src/](src/) | Flask 主应用、制度检索、分级与审核逻辑。独立的 BGE、BM25、Milvus 服务在 [src/services/](src/services/)。 |
| [static/](static/) | 浏览器页面、交互脚本和样式。 |
| [ops/](ops/) | 启停、环境安装、Milvus 部署脚本和 [Python 依赖清单](ops/requirements/)。 |
| [tools/](tools/) | 样本生成与评分、性能测量、模型下载和迁移工具。 |
| [examples/](examples/) | 手工测试包（含制度、CSV、核对答案），以及工作台自带的 [JSON 示例](examples/seed/)。 |
| [docs/enterprise-demo/](docs/enterprise-demo/) | 技术架构图和企业演示讲稿。 |
| [tests/](tests/) | 自动回归测试。 |
| `data/`、`models/`、`vendor/jev/` | 业务数据库、按库训练的模型和本地推理引擎。UIE 权重位于 `.paddlenlp_home/`。 |
| `logs/`、`tmp/` | 服务日志、临时测试和页面验证产物。 |

下面的命令均在项目根目录执行。

## 当前架构

```text
浏览器
  │ HTML / CSS / Vanilla JavaScript
  ▼
Flask 127.0.0.1:4173
  ├── JEV HTTP 客户端 ──▶ jev.exe 127.0.0.1:8017
  │                         └── jevos-v5 / OpenVINO INT8 / CPU
  ├── UIE 实体抽取
  │     └── uie-tiny / PaddlePaddle / CPU / 规则回退
  ├── BGE SetFit 服务 127.0.0.1:4182
  │     └── BGE-base-zh 768维 + SetFit + 校准分类头
  ├── 知识库神经适配器
  │     └── 每知识库独立 BGE SetFit 模型
  ├── 融合裁决器
  │     └── 模型投票 + 相似案例 + 风险证据 + 审核优先级
  ├── RAG 知识检索
  │     ├── BM25 服务 127.0.0.1:4180
  │     └── Milvus 服务 127.0.0.1:4181
  │           └── Milvus Lite / Standalone
  ├── 兼容全局基线
  │     └── char TF-IDF + Logistic Regression
  └── SQLite
        ├── records：文档、知识库归属与人工标签
        ├── prompt_versions：提示词版本
        ├── review_events：操作审计
        ├── model_runs：批处理模型历史
        ├── knowledge_documents：制度、模板和字段说明
        └── vector_items：可替换本地向量索引
```

## 核心能力

### 0. 检索增强判断

知识库文档会按中文句子边界切片，并使用当前冻结编码器生成语义向量。
检索时同时使用向量相似度和 SQLite FTS5 BM25 关键词排序，再通过 Reciprocal
Rank Fusion 合并两路排名。中文在写入 FTS5 前使用 jieba 搜索模式分词，
同时保留连续二元词和英文/数字标识符，兼顾正常词边界、两字字段名、
词频、逆文档频率和长度归一化。所有检索强制按知识库隔离：

```text
当前数据
  ├── 稠密语义相似度
  │     └── Milvus ANN / SQLite 精确检索回退
  └── FTS5 BM25
        └── 独立服务 :4180
        ↓
当前知识库内的制度文档和人工案例
        ↓
JEV / 神经适配器 / 融合裁决
```

RAG 只提供案例和制度依据，不会绕过风险规则直接修改最终等级。所有检索结果保留
文档版本、来源、建议标签和相似度。当前向量后端是 SQLite 本地实现，接口边界与
Milvus/pgvector 一致，后续可以替换而不改业务代码。

### 1. 可解释的融合决策

“融合决策”会同时调用当前可用的 JEV 和知识库神经适配器，并结合：

- 各模型判断及置信度；
- 相似的人工审核案例；
- 规则命中和 UIE 敏感实体；
- 高危风险兜底和模型分歧。

最终结果会给出裁决路径、模型票型、是否需要优先人工复核以及原因。单个模型因环境
不可用时会被跳过并记录，不会拖垮整个分析请求。

审核队列按主动学习优先级排序：

- `P0`：模型分歧大、置信度低或存在高风险证据冲突，立即复核；
- `P1`：存在明显分歧或证据不足，优先复核；
- `P2`：模型结论较稳定，常规复核。

人工审核可填写改判原因。采纳和改判都会更新当前知识库的神经适配器，审核备注会留存在事件审计中。

### 2. 提示词版本管理

“策略设置”页面可以编辑和启用：

- `instructions`：整体判断原则、最高风险规则和提示注入防护。
- `criteria`：L1–L4 各级别定义。
- 变更说明和版本历史。

每次保存都会生成 `prompt-vN`。历史版本可以重新启用，相当于提示词回滚。

调用 JEV 时会自动读取当前启用版本：

```text
当前文本
+ 当前启用的 instructions
+ 当前启用的 criteria
+ 自动检索到的相似人工案例
+ UIE 识别到的实体
→ JEV choice 判断
```

### 3. 知识库神经适配器

默认使用独立 BGE-base-zh-v1.5 服务，为每个知识库训练独立 SetFit 适配器：

- BGE-base 输出 768 维中文语义向量，与 Milvus 默认维度保持一致。
- SetFit 使用同类正例和异类负例微调当前知识库编码器。
- 校准逻辑回归头输出 L1–L4 概率。
- 置信度低于 55% 或最高两类 margin 小于 0.08 时自动转人工。
- 首次训练会微调该知识库的 BGE 编码器；后续新审核默认重新训练校准头，
  不会重复更新编码器权重。
- 每个知识库保存独立模型、样本重放集和元数据。

如果 BGE 服务不可用，系统回退到冻结 ERNIE 分类头：

```text
新知识库或人工反馈
  ↓
冻结 ERNIE 编码为语义向量
  ↓
只更新该知识库的分类头与原型记忆
  ↓
保存 data/neural_adapters/<知识库哈希>.joblib
  ↓
其他知识库和基座模型保持不变
```

这套方式的优点：

- 新知识库不需要重训整个模型。
- 业务 A 的学习不会覆盖业务 B。
- 样本较少时由原型记忆兜底，样本增加后分类头参与判断。
- 已提供 BGE-base 768 维 SetFit 主路径，后续可继续增加 LoRA。

人工审核后会自动更新当前知识库适配器；“微调知识库适配器”按钮会从该
知识库全部已确认数据中找出尚未学习的样本，只编码和吸收新增部分。适配器
保存样本哈希，因此重复点击不会重复编码整库，也不会重复训练相同样本；
每个适配器还记录编码器 ID 和向量维度，编码器不匹配时拒绝加载。兼容的
HashingVectorizer + SGD 分类器只在神经适配器暂不可用时作为单一路径回退，
不会再与神经适配器同时更新。

### 4. UIE 实体抽取

UIE 使用本地 `uie-tiny` 中文实体模型，抽取：

- 姓名
- 手机号
- 身份证号
- 地址
- 电子邮箱
- 银行卡号
- 疾病
- 密码或密钥

抽取结果会脱敏后展示，并作为 JEV 的显式证据。身份证、银行卡、疾病、
密码等实体可以触发高风险兜底。

UIE 模型不可用或推理异常时，系统自动回退到本地正则规则，不会阻断主流程。
模型加载和推理固定在一个专用工作线程中执行，避免 Flask 不同请求线程
复用 Paddle 动态图时出现 `EagerParamBase` 推理错误。
首次加载模型通常需要约 10 秒，后续请求使用内存中的模型。

## 已实现

- 中文长文本输入和 L1–L4 分类分级。
- JEV 本地 CPU 推理、概率输出和多片段概率汇总。
- 超过 5200 字符按句子边界切片，片段间保留约 180 字符重叠。
- 可版本化、启用、回滚的提示词管理。
- 提示注入防护和否定表达说明。
- 相似人工案例自动检索，并动态注入 JEV。
- UIE 中文实体抽取和正则回退。
- 每个知识库独立的冻结编码器神经适配器。
- 每次人工确认后立即更新当前知识库分类头和原型记忆。
- 字符 TF-IDF + 逻辑回归全局基线作为旧流程兼容与效果对比。
- 固定验证集上的人工修正前后效果对比。
- 多模型融合裁决、风险证据兜底和主动审核优先级。
- 人工改判原因留痕，并进入 CSV 导出和审核事件。
- 识别公开 `400/800` 企业服务热线，避免误当作个人手机号。
- 知识库文档切片、语义检索与 FTS5 BM25 混合检索。
- 人工审核案例自动进入 RAG 向量索引。
- SQLite 持久化、审核事件和模型版本历史。
- 中文示例数据、CSV 导入、快捷启动和停止。

## 启动

当前目录已经包含 `.venv`、`.venv-ml`、JEV、UIE、BGE 模型和示例数据。

[start.bat](start.bat)

也可以执行：

```powershell
.\start.bat
```

打开：

```text
http://127.0.0.1:4173/
```

直接打开规则设置页面：

```text
http://127.0.0.1:4173/?view=rules
```

停止服务：双击 `stop.bat`。

标准启动会自动拉起独立 BM25 服务；如果 Milvus 服务尚未运行，自动回退到
SQLite Dense 检索。使用本地 Milvus Lite：

```powershell
.\ops\setup_milvus.ps1
.\ops\start_milvus_lite.ps1
.\start.bat
```

Milvus Lite 数据保存在 `data/milvus_lite/tagloop.db`。停止 Milvus Lite：

```powershell
.\ops\stop_milvus_lite.ps1
```

更大规模测试可安装 Docker 后启动 Milvus Standalone：

```powershell
.\ops\start_milvus.ps1
```

检索服务端口：

```text
4173  Flask 主应用
4180  独立 FTS5 BM25 服务
4181  Milvus HTTP 检索服务
19530 Milvus Standalone gRPC（Docker 模式）
8017  JEV
```

## UIE 环境

当前机器已完成安装。新机器需要分别安装 UIE 和 BGE：

```powershell
.\ops\setup_uie.ps1
.\ops\setup_bge.ps1
```

`ops/setup_bge.ps1` 创建独立的 `.venv-ml`，安装 PyTorch CUDA、SetFit、
Sentence Transformers，并准备 BGE-base-zh-v1.5。`ops/start.ps1` 会自动启动
BGE 服务；模型不存在时会通过 hf-mirror 下载。

从旧 512 维 BGE-small 模型升级时，先启动 BGE 服务，再执行：

```powershell
.\.venv-ml\Scripts\python.exe -m tools.migrate_bge_768
Invoke-RestMethod -Method Post `
  -Uri http://127.0.0.1:4173/api/knowledge/reindex-all `
  -ContentType application/json `
  -Body "{}"
```

迁移脚本会使用原有 `samples.json` 重建每个知识库的 768 维 SetFit 模型，
并把旧模型保存在 `models/setfit-legacy-512/`，便于回滚。

该脚本会安装 PaddlePaddle、PaddleNLP 和 UIE 运行所需依赖，并下载约
288 MiB 的 `uie-tiny` 权重。模型保存在 `.paddlenlp_home/`，不会上传到云端。

如果 BGE 安装失败，系统回退到 UIE 内部 ERNIE 分类头；如果 UIE 也失败，
仍可使用 JEV、兼容分类器和规则回退。

## 页面使用流程

前端按用户任务分为五个工作区：

1. **工作台**：新建单篇分级、导入 CSV、查看当前待办和知识库状态。
2. **人工审核**：服务端分页加载记录，确认或改判等级，查看证据与相似案例。
3. **知识与模型**：管理当前知识库的制度文档，启动知识库模型更新和索引重建。
4. **评估与发布**：查看人工反馈前后的固定验证集指标。
5. **规则设置**：编辑四级定义和判断原则，启用或回滚规则版本。

训练、索引重建和效果计算通过后台任务执行，页面可立即返回。
`/api/state` 默认不再携带全部审核记录；审核队列使用 `/api/records` 分页读取。

### 企业 CSV 批次

1. 打开「工作台」顶部的「企业批量分级」，填写知识库名称并点「去准备制度」。在下一页添加制度并填写版本。
2. 制度就绪后，下载导入模板，填写唯一的资产 ID（`external_id`）、待分级文本（`text`）和可选来源（`source`）。点「上传待分级 CSV」，系统会打开该批次的审核页。同一知识库重复提交相同清单会复用批次。
3. 在「人工审核」选择批次。系统显示建议、检索到的制度片段和人工复核提示。处理失败或服务重启后，可用「继续生成建议」处理剩余行。定级时填写审核人，改判和手工定级需填写理由。
4. 全部确认后点「导出最终结果」，用 `external_id` 回填台账。审核中可以「导出当前进度」。未确认行的 `final_label` 留空。批次文件包含审核人、时间、理由、制度引用和审核历史。用 Excel 导入时，将资产 ID 列指定为文本，以保留前导零。

审核人是试点现场填写的姓名，本机 MVP 不验证账号身份。

## 手动大量数据测试

当前工作区已生成 `examples/manual_20261116/`：

- `spot_check_20.csv`：20 条快速验证数据。
- `review.csv`：1000 条待人工审核数据。
- `training.csv`：400 条带标签训练数据。
- `knowledge_docs.json`：8 篇分类制度。
- `manifest.json`：标准答案。

测试知识库为 `手动测试知识库_manual_20261116`。数据包已加载到当前应用，
后续也可以重新生成：

```powershell
.\.venv\Scripts\python.exe -m tools.manual_test_kit generate `
  --review-count 1000 `
  --train-count 400
```

人工审核后自动评分：

```powershell
.\.venv\Scripts\python.exe -m tools.manual_test_kit score `
  --run-dir .\examples\manual_20261116
```

## CSV 格式

```csv
text,label,source
"employee.mobile VARCHAR(20) 员工手机号",L3 敏感,hr.employee
"health.diagnosis VARCHAR(500) 医疗诊断",L4 核心,clinical.record
"catalog.public_price DECIMAL 公开商品价格",L1 公开,governance.catalog
```

也支持中文表头：`文本,标签,来源`。单行最多 100000 字符，单次最多 2000 行，
文件上限 8 MB，编码支持 UTF-8 和 GB18030。

## 关键文件

- `src/app.py`：Flask API、SQLite、提示词、审核、重训和效果对比。
- `src/fusion.py`：多模型融合、案例支持和审核优先级计算。
- `src/local_engine.py`：JEV 启停、长文本切片、提示词和概率汇总。
- `src/entity_extractor.py`：UIE 懒加载、实体抽取和规则回退。
- `src/online_learning.py`：旧知识库兼容的增量 SGD 学习器。
- `src/neural_learning.py`：冻结 ERNIE 编码、知识库隔离分类头和原型记忆。
- `src/retrieval.py`：RAG 文档切片、向量索引、混合检索和可替换后端接口。
- `src/services/bm25_service.py`：独立 FTS5 BM25 HTTP 服务。
- `src/services/milvus_service.py`：独立 Milvus Dense 检索 HTTP 服务。
- `src/services/bge_service.py`：BGE 向量化和每知识库 SetFit 微调服务。
- `src/bge_adapter.py`：主应用使用的 BGE/SetFit HTTP 客户端。
- `tools/benchmark_retrieval.py`：SQLite、BM25、Milvus 延迟基准。
- `ops/start_milvus_lite.ps1`：Windows 本地 Milvus Lite 启动。
- `ops/docker-compose.milvus.yml`：Milvus Standalone 测试编排。
- `static/index.html`、`static/app.js`、`static/styles.css`：任务导向前端。
- `tools/download_uie_model.py`：下载 UIE 模型资源。
- `ops/setup_uie.ps1`：安装 UIE 可选环境。
- `vendor/jev/`：JEV 程序、OpenVINO 和 `jevos-v5` 模型。

## API

```text
POST /api/documents/analyze
POST /api/suggest
GET  /api/state
GET  /api/records
GET  /api/records/<id>
GET  /api/tasks
GET  /api/tasks/<task-id>
POST /api/tasks/train-adapter
POST /api/tasks/reindex
POST /api/tasks/sync-indexes
POST /api/tasks/train-baseline
POST /api/tasks/human-tuning
GET  /api/prompts
POST /api/prompts
POST /api/prompts/<id>/activate
GET  /api/entities/status
POST /api/entities/extract
POST /api/records/<id>/entities
POST /api/records/<id>/reanalyze
POST /api/records/<id>/review
GET  /api/neural/status
POST /api/neural/adapt
GET  /api/knowledge/status
GET  /api/knowledge/documents
POST /api/knowledge/documents
DELETE /api/knowledge/documents/<id>
POST /api/knowledge/search
POST /api/knowledge/reindex-cases
POST /api/knowledge/sync-indexes
POST /api/knowledge/reindex-all
POST /api/train
GET  /api/experiments/human-tuning
```

## 边界

- 这是单机 MVP，没有账号、多租户、审批和权限隔离。
- JEV 权重保持冻结；BGE 编码器按知识库独立微调，后续人工审核默认更新分类头。
- UIE 只扫描与敏感关键词相关的候选窗口，极长文本可能截断部分窗口。
- 当前验证集很小，效果对比只用于验证机制，不代表生产准确率。
- 正式上线还需要生产数据库接入、双人复核、灰度、回滚和模型漂移监控。

## 测试

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

启动工作台后，用内置 20 条样本演练导入、按制度生成建议、审核及导出。该工具使用本机 JEV 与 BGE 做推理，测试记录、审核反馈和索引写入临时目录。

```powershell
.\.venv\Scripts\python.exe -m tools.policy_pilot_smoke
```

混合检索大规模基准：

```powershell
.\.venv\Scripts\python.exe -m tools.benchmark_retrieval `
  --documents 10000 `
  --queries 200 `
  --dimension 768 `
  --bm25-url http://127.0.0.1:4180 `
  --milvus-url http://127.0.0.1:4181
```

脚本使用独立的临时知识库，输出写入耗时、平均延迟、P50、P95、最大延迟和
平均返回数量，并在完成后清理远程测试数据。

只运行真实 UIE 模型冒烟测试：

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_uie_real_model.py" -v
```

冒烟测试会从两个不同调用线程执行真实模型推理，要求结果来源必须为
`uie-tiny`、身份证实体仍为脱敏值，并验证冻结 ERNIE 编码器输出的
归一化语义向量。模型文件不存在时测试会跳过；只要模型已安装但加载或
推理失败，测试就会失败，规则回退不能视为通过。
