# 分级台前端

Vue 3 负责页面和组件，Vite 负责开发与构建。所有业务请求通过 `/api` 访问 FastAPI，业务接口由 Uvicorn 提供服务。

需要 Node.js 20.19+ 或 22.12+，当前验收使用 Node.js 24。

## 开发

在项目根目录启动接口服务。

```powershell
.\.venv\Scripts\python.exe -m src.app --port 4174
```

在另一个终端进入 frontend，运行以下命令。

```powershell
npm ci
npm run dev
```

访问 http://127.0.0.1:4173/。Vite 将 `/api` 和 `/health` 代理给 4174。验证隔离实例时可设置 `TAGLOOP_API_URL`，例如 `http://127.0.0.1:4274`。

## 验证与构建

```powershell
npm test
npm run build
```

`dist/` 是构建结果，`node_modules/` 是安装的依赖，两者均由命令生成。组件源码在 `src/`。

## 单机试点

构建后，在项目根目录运行 `start.bat`。它分别启动 FastAPI 接口进程与前端静态服务进程。前端静态服务由 `tools/serve_frontend.py` 提供并转发 API 请求，试点机器使用已构建的交付包即可运行。`stop.bat` 同时停止两者和脚本管理的模型服务。

## 代码位置

| 路径 | 职责 |
| --- | --- |
| `src/api/client.js` | HTTP 请求、错误和后台任务等待 |
| `src/stores/workspace.js` | 知识库、批次、页面状态与请求去重 |
| `src/composables/useTableImport.js` | 文件预览、配置失效、取消和确认导入 |
| `src/components/ImportPreviewDialog.vue` | 原表列映射、默认值、错误行号与预览 |
| `src/composables/useReview.js` | 审核草稿、请求隔离、保存、重算及批量令牌 |
| `src/components/ReviewQueue.vue` | 记录列表、勾选与分页 |
| `src/components/ReviewDetail.vue` | 制度依据、人工确认与保护措施登记 |
| `src/views/ClassificationView.vue` | 上传、核对、保存导出的连续工作区 |
| `src/views/TrainingView.vue` | 独立模型训练、历史样本导入和模型调用包下载 |
| `src/views/KnowledgeView.vue` | 企业制度与规则，可嵌入首次分级流程 |
| `tests/` | 上传与审核并发回归 |

生产分级仅保留 BGE 学习分类入口。旧基础分类器、在线分类与旧效果对比页面已移除。历史训练样本导入只保存数据，使用「训练本库 BGE 模型」显式训练。

真实 BGE 训练的浏览器验收可在已有命令后加 `--train-bge true`，请使用隔离的 BGE 模型目录。

日常分类分级和模型训练为两个主入口；保存审核只更新案例索引，不训练模型。模型下载接口为 GET /api/models/export（kind=classification 或 reason），配套 GET /api/models/export/status。
