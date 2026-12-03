# 企业原表导入

用户已选择并要求执行“先降低准备数据的成本”：接住原来的 Excel/CSV、对应列名、检查缺项。保持现有制度分级、审核、导出链路，不重新训练、不生成或修改现有试点 ZIP，不提交 Git。

采用服务器解析原表、页面预览和人工确认列对应的方式。相较于要求用户重做模板，这能保留原表结构；数据库直连和模型猜测列含义留到以后。使用现有 Flask 和原生前端样式，新增 openpyxl 读取 .xlsx，不执行公式。

## 用户流程

上传表格 → 选择工作表/表头行 → 确认“本系统字段 ← 原表列” → 检查前十行和全部行的缺项 → 确认导入 → 原有审核页。

常见中文、英文列名自动对应。重名或多个候选列要求手动选择，不随便选一个。可在整批填写一次盘点期和共同的来源、用途、责任部门、共享范围、内容版本等，仅补空白，不覆盖原表非空数据。盘点期缺列时，页面显式提供当天日期作为可改的整批值。

资产编号、数据描述缺失、编号重复、公式编号等错误阻止整批导入，显示原表行号。资产路径、类别、用途、责任部门、共享范围、内容版本缺失仅提示，允许进入逐条审核，但不能批量确认或沿用上期。系统不编造缺失业务信息。忽略完全空白行，不静默删除有内容的坏行。

预览不写库、不排分析任务。确认时服务端重新解析和验证文件及选择，不能信任浏览器的预览结果。多个导入弹层/知识库切换/请求乱序不得串入另一个库。取消不入库。

旧 POST /api/batches 直接 CSV 接口保持兼容；页面改用带预览的新入口。规范 CSV 及 CRM 两期原有结果继续有效。

## 接口

新模块 src/table_import.py：

`prepare_import(payload: bytes, filename: str, *, sheet: str | None = None, header_row: int | None = None, mapping: dict | None = None, defaults: dict | None = None) -> tuple[dict, list[dict]]`

返回预览与已规范化的全部 rows。规范化 row 为 `{external_id, text, source, asset_context}`；asset_context 含 governance.ASSET_FIELDS 全部字段及 inventory_round，允许路径等业务字段为空，但盘点期必须有值。兼容旧模板 scan_sample：仅使用本地格式规则提取并合并 scan_category，原文不进入规范化 rows 或预览；columns.sample 和 rows.values 对该列只显示“已提供（仅识别格式）”，不执行、不保存、不送模型。缺失信息不自动补造。

预览 JSON：

- file_name, sheets（工作表名字符串列表；CSV为空）, sheet（CSV为null）, header_row（1起算）。
- columns: `[{index: 0, label: "原列名", sample: "示例值"}]`。
- fields: `[{key, label, required}]`，固定字段 external_id,text,source,asset_path,category,purpose,owner,sharing,revision,inventory_round,scan_category,scan_sample；required仅编号、描述。
- mapping: `{field: column_index_or_null}`；mapping_candidates: `{field: [column_indexes]}`。一个原表列最多对应一个目标字段。
- defaults: 用户明确提供的整批空值补充。
- total_rows, valid_rows, can_import, error_count, warning_count；errors/warnings各最多50项，项为 `{row: 原行号或null, field, message}`。
- rows: 最多10条 `{row, values: {canonical: string}, missing_fields: [canonical]}`，示例转义显示。

POST /api/batches/preview 与 POST /api/batches/import 均为 multipart：file、knowledge_base、sheet、header_row、mapping(JSON对象字符串)、defaults(JSON对象字符串)。初次可省 sheet/header_row/mapping。需要知识库存在有效制度。预览直接返回预览 JSON；即使数据错误也返回200并can_import=false；格式损坏或参数非法返回400。确认若错误返回400并附preview；成功返回旧链路格式202 `{batch_id,total,task}`。

文件大小沿用8MB上限；最多2000条非空记录，最多200列。支持 UTF-8/GB18030 CSV、逗号/制表符/分号，以及普通 .xlsx；多工作表可选，前置说明行可指定表头。拒绝 .xls/.xlsm，提示另存 .xlsx 或 CSV；限制压缩展开量，拒绝损坏文件。Excel数值编号按纯零格式补足前导零，不能还原的超长数值编号报错；Excel公式不执行，已映射公式单元格要求转成值。

## 验收

自动化覆盖列名识别/歧义、GB CSV、说明行、多工作表、编号前导零、坏行/重复ID/公式、缺失字段默认值、超限、预览无写入、确认重新校验和制度库范围；原有测试回归。浏览器用 CRM 原表的中文列 Excel 变体走上传预览、调整列、共同值、确认、审核、导出，并验证取消、缺项和乱序不串库。只使用临时数据库和试点禁训模式，保留正式数据库与模型指纹。
