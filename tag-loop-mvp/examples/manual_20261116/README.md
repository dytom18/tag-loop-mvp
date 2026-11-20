# 手动测试数据包

知识库为 `手动测试知识库_manual_20261116`。

- `spot_check_20.csv` 提供 20 条快速手动验证数据。
- `review.csv` 提供 1,000 条完整待审核数据。
- `training.csv` 提供 400 条带标签训练数据。
- `knowledge_docs.json` 提供 8 篇分类制度和判定规则。
- `manifest.json` 保存标准答案和数据集信息。

在项目根目录运行以下命令，将样本加载到正在运行的应用。加载会往指定服务写入制度和测试记录。

```powershell
.\.venv\Scripts\python.exe -m tools.manual_test_kit load --run-dir .\examples\manual_20261116
```

如果当前环境没有全局模型，增加 `--include-training`。只导入 20 条快速样例时，使用 `--review-file spot_check_20.csv`。

打开 [工作台](http://127.0.0.1:4173/)，在「知识库 / 业务域」选择 `手动测试知识库_manual_20261116`，逐条确认、改判并填写原因。完成后在项目根目录运行评分。

```powershell
.\.venv\Scripts\python.exe -m tools.manual_test_kit score --run-dir .\examples\manual_20261116
```
