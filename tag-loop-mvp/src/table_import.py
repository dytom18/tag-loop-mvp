"""Read and validate original asset tables without persisting their contents."""

from __future__ import annotations

import csv
import io
import re
import unicodedata
from collections import defaultdict
from contextlib import closing
from datetime import datetime, time
from decimal import Decimal
from itertools import chain
from pathlib import PurePath
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile, ZipFile
from zlib import error as ZipDataError

from openpyxl import load_workbook
from openpyxl.cell.read_only import ReadOnlyCell
from openpyxl.utils.exceptions import InvalidFileException
from openpyxl.worksheet._reader import WorkSheetParser

from . import asset_governance as governance
from .field_inventory import COLUMNS, GROUP_FIELDS, IDENTITY, FieldInventory
from .sensitive_rules import scan_sample_categories

MAX_FILE_BYTES = 8 * 1024 * 1024
MAX_XLSX_EXPANDED_BYTES = 64 * 1024 * 1024
MAX_ROWS = 2000
MAX_COLUMNS = 200
MAX_ISSUE_DETAILS = 50
MAX_PREVIEW_ROWS = 10
MAX_EXCEL_ROW = 1_048_576
HEADER_SEARCH_DISTANCE = 20
SAMPLE_PLACEHOLDER = "已提供（仅识别格式）"

FIELD_LABELS = {
    "external_id": "资产编号",
    "text": "数据描述",
    "source": "来源",
    **governance.ASSET_FIELD_LABELS,
    "inventory_round": "盘点期",
    "scan_category": "授权扫描类别",
    "scan_sample": "授权扫描样本",
    **{key: names[0] for key, names in COLUMNS.items()},
}
REQUIRED_COLUMNS = ("external_id", "text")
DEFAULT_FIELDS = {"source", "category", "purpose", "owner", "sharing", "revision", "inventory_round"}
FIELD_ALIASES = {
    "external_id": ("id", "asset_id", "record_id", "编号", "资产ID", "数据ID", "记录ID", "数据编号", "记录编号"),
    "text": ("description", "data_description", "asset_description", "content", "文本", "内容", "描述", "字段描述", "字段信息", "资产描述"),
    "source": ("data_source", "source_system", "数据来源", "来源系统", "所属系统", "系统名称", "系统来源", "渠道"),
    "asset_path": ("path", "data_path", "路径", "数据路径", "库表字段", "表字段"),
    "category": ("data_category", "asset_category", "类别", "资产类别", "申报类别", "数据类别"),
    "purpose": ("data_purpose", "business_purpose", "用途", "使用目的", "数据用途", "使用场景"),
    "owner": ("department", "owner_department", "所属部门", "归属部门", "负责部门"),
    "sharing": ("sharing_scope", "share_scope", "共享", "可见范围", "共享级别"),
    "revision": ("version", "content_version", "版本", "修订版本", "数据版本"),
    "inventory_round": ("inventory_period", "inventory_date", "盘点日期", "盘点批次", "盘点周期"),
    "scan_category": ("scan_categories", "扫描类别", "扫描类型", "识别类别"),
    "scan_sample": ("扫描样本", "格式扫描样本"),
    **COLUMNS,
}


class ImportPreviewError(ValueError):
    """A worksheet error with enough preview metadata to select another sheet."""

    def __init__(self, message, preview):
        super().__init__(message)
        self.preview = preview


def _header_key(label):
    normalized = unicodedata.normalize("NFKC", label).casefold()
    return re.sub(r"[\s_\-]+", "", normalized)


ALIAS_FIELDS = {
    _header_key(alias): field
    for field, label in FIELD_LABELS.items()
    for alias in (field, label, *FIELD_ALIASES[field])
}
OLD_LABEL_HEADERS = {
    _header_key(label) for label in (
        "label", "target", "old_label", "level", "data_level", "security_level",
        "classification", "标签", "旧标签", "分级", "级别", "数据级别", "安全级别",
        "分级结果", "分级标签", "原有标签", "现有级别", "已有级别", "原分级", "人工标签",
    )
}


def _cell_text(cell):
    value = cell.value if isinstance(cell, ReadOnlyCell) else cell
    if value is None:
        return ""
    if isinstance(value, datetime):
        return value.date().isoformat() if value.time() == time() else value.isoformat()
    if isinstance(value, float):
        decimal = Decimal(str(value))
        if decimal.is_finite():
            text = format(decimal, "f")
            return text.rstrip("0").rstrip(".") if "." in text else text
    return str(value).strip()


def _is_nonempty(cell):
    if isinstance(cell, ReadOnlyCell):
        return cell.value is not None and (not isinstance(cell.value, str) or bool(cell.value.strip()))
    return bool(cell and cell.strip())


def _find_header(entries, selected):
    if selected is not None:
        for number, cells in entries:
            if number == selected:
                return (number, cells), entries
            if number > selected:
                break
        raise ValueError("指定的表头行不存在")

    for entry in entries:
        number, cells = entry
        labels = [_header_key(_cell_text(cell)) for cell in cells if _is_nonempty(cell)]
        if not labels:
            continue
        if len(labels) != 1 or labels[0] in ALIAS_FIELDS:
            return entry, entries
        # A one-cell title can precede a conventional multi-column table.
        buffered = []
        for following in entries:
            row_number, row = following
            if any(map(_is_nonempty, row)):
                buffered.append(following)
            if row_number > number + HEADER_SEARCH_DISTANCE:
                break
            fields = {ALIAS_FIELDS.get(_header_key(_cell_text(cell))) for cell in row}
            if set(REQUIRED_COLUMNS) <= fields or set(IDENTITY) <= fields:
                return following, entries
        return entry, chain(buffered, entries)
    return (1, []), iter(())


def _csv_rows(contents, delimiter):
    with io.StringIO(contents, newline="") as stream:
        reader = csv.reader(stream, delimiter=delimiter, strict=True)
        try:
            while True:
                number = reader.line_num + 1
                yield number, next(reader)
        except StopIteration:
            return
        except csv.Error as exc:
            raise ValueError(f"CSV 第 {number} 行的引号或字段格式不正确") from exc


def _choose_csv_rows(payload, header_row):
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            contents = payload.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError("无法读取 CSV 编码，请另存为 UTF-8 或 GB18030 的 CSV")
    if re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", contents):
        raise ValueError("文件包含无效文本，请另存为 CSV")

    preferred = ","
    best_score = (-1, -1)
    for separator in (",", "\t", ";"):
        with closing(_csv_rows(contents, separator)) as entries:
            try:
                (_, row), _ = _find_header(entries, header_row)
            except ValueError:
                continue
        keys = [_header_key(label) for label in row if label.strip()]
        score = (len({ALIAS_FIELDS[key] for key in keys if key in ALIAS_FIELDS}), len(keys))
        if score > best_score:
            preferred, best_score = separator, score
    return _csv_rows(contents, preferred)


WORKBOOK_ERRORS = (
    AttributeError, BadZipFile, IndexError, InvalidFileException, KeyError,
    OSError, OverflowError, ParseError, TypeError, ValueError,
)


def _validate_xlsx_package(payload):
    try:
        with ZipFile(io.BytesIO(payload)) as package:
            members = package.infolist()
            if sum(member.file_size for member in members) > MAX_XLSX_EXPANDED_BYTES:
                raise ValueError("Excel 压缩展开后超过 64 MB，请拆分文件")
            for member in members:
                name = member.filename.lower()
                if name.endswith("/vbaproject.bin"):
                    raise ValueError("请将含宏的电子表格另存为 .xlsx 或 CSV")
                xml = name.endswith((".xml", ".rels"))
                with package.open(member) as stream:
                    tail = b""
                    while chunk := stream.read(64 * 1024):
                        if xml:
                            contents = tail + chunk.replace(b"\0", b"")
                            if b"<!DOCTYPE" in contents:
                                raise ValueError("Excel 文件包含无法导入的 XML 声明")
                            tail = contents[-8:]
    except (BadZipFile, NotImplementedError, OSError, RuntimeError, ZipDataError) as exc:
        raise ValueError("无法读取 Excel 文件，请另存为 .xlsx 后重试") from exc


def _xlsx_rows(sheet):
    # Stream actual worksheet rows. ReadOnlyWorksheet.iter_rows trusts cached
    # dimensions and pads sparse sheets, which can hide columns or waste memory.
    with sheet._get_source() as source:
        book = sheet.parent
        parser = WorkSheetParser(
            source, sheet._shared_strings, data_only=False, epoch=book.epoch,
            date_formats=book._date_formats, timedelta_formats=book._timedelta_formats,
        )
        entries = parser.parse()
        previous = 0
        while True:
            try:
                number, raw = next(entries)
            except StopIteration:
                break
            except WORKBOOK_ERRORS as exc:
                raise ValueError("Excel 工作表格式损坏，请另存为 .xlsx 后重试") from exc
            if not previous < number <= MAX_EXCEL_ROW:
                raise ValueError("Excel 工作表的行号无效")
            previous = number
            cells = {}
            for cell in raw:
                index = cell["column"] - 1
                if cell["row"] != number or index in cells or index < 0:
                    raise ValueError("Excel 工作表包含无效或重复的单元格")
                if not 0 <= cell["style_id"] < len(book._cell_styles):
                    raise ValueError("Excel 工作表含无效的单元格格式")
                if cell["value"] is None:
                    continue
                if index >= MAX_COLUMNS:
                    raise ValueError("表格最多支持 200 列，请删除多余列")
                cells[index] = ReadOnlyCell(sheet, **cell)
            yield number, [cells.get(index) for index in range(max(cells, default=-1) + 1)]


def _read_table(header, data):
    width = len(header)
    rows = []
    for number, cells in data:
        width = max(width, len(cells))
        if width > MAX_COLUMNS:
            raise ValueError("表格最多支持 200 列，请删除多余列")
        if any(map(_is_nonempty, cells)):
            rows.append((number, cells))
            if len(rows) > MAX_ROWS:
                raise ValueError("单次最多导入 2000 条非空记录，请拆分文件")
    if width > MAX_COLUMNS:
        raise ValueError("表格最多支持 200 列，请删除多余列")
    labels = [_cell_text(cell) for cell in header] + [""] * (width - len(header))
    return labels, rows


def _resolve_mapping(labels, selection):
    candidates = {field: [] for field in FIELD_LABELS}
    old_label_columns = []
    for index, label in enumerate(labels):
        key = _header_key(label)
        field = ALIAS_FIELDS.get(key)
        if field:
            candidates[field].append(index)
        if key in OLD_LABEL_HEADERS:
            old_label_columns.append(index)

    explicit = {}
    taken = set()
    for field, index in selection.items():
        if index is not None:
            if type(index) is not int or not 0 <= index < len(labels):
                raise ValueError(f"{FIELD_LABELS[field]}对应的列编号无效")
            if index in taken:
                raise ValueError("同一个原表列不能对应多个字段")
            if index in candidates["scan_sample"] and field != "scan_sample":
                raise ValueError("授权扫描样本列只能对应授权扫描样本")
            taken.add(index)
        explicit[field] = index

    mapping = {
        field: explicit[field] if field in explicit else (
            matches[0] if len(matches) == 1 and matches[0] not in taken else None
        )
        for field, matches in candidates.items()
    }
    return candidates, mapping, old_label_columns


def _read_value(cell, field):
    if isinstance(cell, ReadOnlyCell):
        if cell.data_type == "f":
            raise ValueError("含 Excel 公式，请复制该单元格并粘贴为值")
        if cell.data_type == "e":
            raise ValueError("含 Excel 错误值，请在原表中更正")
        if field == "external_id" and cell.data_type == "d":
            raise ValueError("Excel 编号使用了日期或时间格式，请按原显示值转成文本")
    value = _cell_text(cell)
    if field == "external_id":
        if value.startswith(("=", "+", "-", "@")):
            raise ValueError("编号含公式前缀，请填写原始资产编号")
        if isinstance(cell, ReadOnlyCell) and cell.data_type == "n":
            number = Decimal(str(cell.value))
            if not number.is_finite() or number.adjusted() >= 15 or len(number.normalize().as_tuple().digits) > 15:
                raise ValueError("Excel 数值编号超过可靠精度，请用文本格式重新填写原始编号")
            number_format = cell.number_format
            if number_format.casefold() == "general":
                return value
            if number == number.to_integral_value() and re.fullmatch(r"0+", number_format):
                return format(number, ".0f").zfill(len(number_format))
            raise ValueError("Excel 数值编号使用了无法保真的显示格式，请按原显示值转成文本")
    return value


def _column_samples(labels, data, sample_columns, id_column):
    samples = {}
    for _, cells in data:
        for index, cell in enumerate(cells):
            if index in samples or not _is_nonempty(cell):
                continue
            if index in sample_columns:
                samples[index] = SAMPLE_PLACEHOLDER
            else:
                try:
                    samples[index] = _read_value(cell, "external_id" if index == id_column else "")[:160]
                except ValueError:
                    samples[index] = "请检查原单元格"
        if len(samples) == len(labels):
            break
    return [{"index": index, "label": label, "sample": samples.get(index, "")}
            for index, label in enumerate(labels)]


class _Issues:
    def __init__(self):
        self.count = 0
        self.details = []
        self.by_field = defaultdict(int)

    def add(self, row, field, message):
        self.count += 1
        self.by_field[field] += 1
        if len(self.details) < MAX_ISSUE_DETAILS:
            self.details.append({"row": row, "field": field, "message": message})


def _validate_data(data, mapping, candidates, defaults, old_label_columns, inventory):
    errors, warnings = _Issues(), _Issues()
    if old_label_columns:
        warnings.add(None, "label", "检测到原表分级或标签列，新批次不会采用旧标签")
    required = (IDENTITY if inventory else REQUIRED_COLUMNS) + ("inventory_round",)
    field_headers = all(candidates[key] or mapping[key] is not None for key in IDENTITY)
    ambiguous = [field for field, indexes in candidates.items() if len(indexes) > 1 and mapping[field] is None
                 and (inventory or field not in COLUMNS or (field_headers and field in IDENTITY))]
    for field in ambiguous:
        errors.add(None, field, f"有多列可对应{FIELD_LABELS[field]}，请核对并选择")
    unmapped_required = [
        field for field in required if mapping[field] is None and not defaults.get(field) and field not in ambiguous
    ]
    for field in unmapped_required:
        label = FIELD_LABELS[field]
        if field == "inventory_round":
            errors.add(None, field, "请选择盘点期对应列，或填写整批盘点期")
        else:
            errors.add(None, field, f"请选择{label}对应列")
    if not data:
        errors.add(None, "file", "表头之后没有可导入的非空数据")

    invalid = set()
    values_by_row = {}
    ids = defaultdict(list)
    first_round = ""
    for number, cells in data:
        values = {}
        bad_fields = set()
        for field, index in mapping.items():
            if not inventory and field in COLUMNS:
                continue
            cell = cells[index] if index is not None and index < len(cells) else None
            try:
                default = "" if inventory and field in (*GROUP_FIELDS, "source") else defaults.get(field, "")
                values[field] = _read_value(cell, field) or default
            except ValueError as exc:
                values[field] = ""
                bad_fields.add(field)
                errors.add(number, field, str(exc))

        for field in required:
            if not values[field] and field not in bad_fields and field not in unmapped_required and field not in ambiguous:
                errors.add(number, field, f"缺少{FIELD_LABELS[field]}")
                bad_fields.add(field)

        if inventory:
            for field in ("database_name", "schema_name", "table_name", "column_name", "source"):
                if len(values[field]) > 500:
                    errors.add(number, field, f"{FIELD_LABELS[field]}不能超过 500 字符")
                    bad_fields.add(field)
        if inventory and all(values[field] for field in IDENTITY) and not bad_fields.intersection((*COLUMNS, "source")):
            inventory.organize(number, values, defaults)
            if values["external_id"].startswith(("=", "+", "-", "@")):
                errors.add(number, "external_id", "生成的编号含公式前缀，请检查来源、库名和表名")
                bad_fields.add("external_id")
            if not values["text"] and not bad_fields.intersection({"column_comment", "text"}):
                errors.add(number, "text", "无法确定字段含义，请在字段清单中补充描述")
                bad_fields.add("text")

        round_value = values["inventory_round"]
        if round_value:
            first_round = first_round or round_value
            if round_value != first_round:
                errors.add(number, "inventory_round", "同一份资产清单必须使用一个盘点期")
                bad_fields.add("inventory_round")
        if values["external_id"]:
            ids[values["external_id"]].append(number)

        for field, limit in (("text", 100_000), ("scan_sample", 2000), *(
            (field, 500) for field in (*governance.ASSET_FIELDS, "inventory_round")
        )):
            if len(values[field]) > limit:
                errors.add(number, field, f"{FIELD_LABELS[field]}不能超过 {limit} 字符")
                bad_fields.add(field)
        if values["scan_sample"]:
            if "scan_sample" not in bad_fields:
                categories = scan_sample_categories(values["scan_sample"]) or ["未识别"]
                if values["scan_category"]:
                    categories.insert(0, values["scan_category"])
                values["scan_category"] = "、".join(dict.fromkeys(categories))
            values["scan_sample"] = SAMPLE_PLACEHOLDER

        for field in governance.missing_asset_fields(values):
            if field not in bad_fields:
                warnings.add(number, field, f"缺少{FIELD_LABELS[field]}，导入后请逐条核对")
        if bad_fields or unmapped_required or ambiguous:
            invalid.add(number)
        values_by_row[number] = values

    for numbers in ids.values():
        if len(numbers) > 1:
            first = numbers[0]
            for number in numbers:
                other = numbers[1] if number == first else first
                errors.add(number, "external_id", f"资产编号与第 {other} 行重复")
            invalid.update(numbers)

    preview_rows = [
        {"row": number, "values": values, "missing_fields": [
            field for field in FIELD_LABELS
            if field in (*required, *REQUIRED_COLUMNS, *governance.ASSET_FIELD_LABELS) and not values.get(field)
        ]}
        for number, values in list(values_by_row.items())[:MAX_PREVIEW_ROWS]
    ]
    rows = [
        {
            "external_id": values["external_id"],
            "text": values["text"],
            "source": values["source"],
            "asset_context": {field: values[field] for field in (*governance.ASSET_FIELDS, "inventory_round")},
        }
        for number, values in values_by_row.items()
        if number not in invalid
    ]
    return errors, warnings, preview_rows, rows


def _preview_metadata(filename, sheets, sheet, header_row, defaults):
    return {
        "file_name": filename, "sheets": sheets, "sheet": sheet, "header_row": header_row,
        "fields": [{"key": field, "label": label, "required": field in REQUIRED_COLUMNS}
                   for field, label in FIELD_LABELS.items()],
        "defaults": defaults,
    }


def prepare_import(
    payload: bytes, filename: str, *, sheet: str | None = None, header_row: int | None = None,
    mapping: dict | None = None, defaults: dict | None = None,
    table_defaults: dict | None = None, descriptions: dict | None = None,
) -> tuple[dict, list[dict]]:
    """Return the JSON-ready preview and normalized rows that pass row validation."""
    if not isinstance(payload, bytes) or not isinstance(filename, str) or not filename.strip():
        raise ValueError("请选择要导入的表格文件")
    if len(payload) > MAX_FILE_BYTES:
        raise ValueError("表格文件最多支持 8 MB，请拆分文件")
    if sheet is not None and (not isinstance(sheet, str) or not sheet):
        raise ValueError("请选择有效的工作表")
    if header_row is not None and (type(header_row) is not int or header_row <= 0):
        raise ValueError("表头行号必须是大于零的整数")
    if mapping is not None and (not isinstance(mapping, dict) or mapping.keys() - FIELD_LABELS.keys()):
        raise ValueError("列对应包含未知字段或格式不正确")
    if defaults is not None and (not isinstance(defaults, dict) or defaults.keys() - DEFAULT_FIELDS):
        raise ValueError("整批补充值包含不支持的字段或格式不正确")
    if defaults and any(not isinstance(value, str) for value in defaults.values()):
        raise ValueError("整批补充值必须使用文本")
    normalized_defaults = {field: value.strip() for field, value in (defaults or {}).items()}
    if any(value is not None and not isinstance(value, dict) for value in (table_defaults, descriptions)):
        raise ValueError("按表补充和字段描述必须按表名、行号提交")

    filename = filename.strip()
    suffix = PurePath(filename).suffix.lower()
    sheets = []
    if suffix == ".csv":
        if sheet is not None:
            raise ValueError("CSV 文件无需选择工作表")
        with closing(_choose_csv_rows(payload, header_row)) as entries:
            (selected_header, header), records = _find_header(entries, header_row)
            labels, data = _read_table(header, records)
    elif suffix == ".xlsx":
        _validate_xlsx_package(payload)
        try:
            book = load_workbook(io.BytesIO(payload), read_only=True, data_only=False, keep_links=False)
        except WORKBOOK_ERRORS as exc:
            raise ValueError("无法读取 Excel 文件，请另存为 .xlsx 后重试") from exc
        with closing(book):
            sheets = [worksheet.title for worksheet in book.worksheets]
            if not sheets or (sheet is not None and sheet not in sheets):
                raise ValueError("文件中没有可选的工作表，请核对工作表名称")
            sheet = sheet if sheet is not None else sheets[0]
            selected_header = header_row or 1
            try:
                with closing(_xlsx_rows(book[sheet])) as entries:
                    (selected_header, header), records = _find_header(entries, header_row)
                    labels, data = _read_table(header, records)
            except ValueError as exc:
                message = str(exc)
                preview = {
                    **_preview_metadata(filename, sheets, sheet, selected_header, normalized_defaults),
                    "columns": [], "mapping": dict.fromkeys(FIELD_LABELS),
                    "mapping_candidates": {field: [] for field in FIELD_LABELS},
                    "total_rows": 0, "valid_rows": 0, "can_import": False, "rows": [],
                    "error_count": 1, "errors": [{"row": None, "field": "file", "message": message}],
                    "warning_count": 0, "warnings": [],
                }
                raise ImportPreviewError(message, preview) from exc
    else:
        raise ValueError("请将表格另存为普通 .xlsx 或 CSV 后上传")

    candidates, selected_mapping, old_label_columns = _resolve_mapping(labels, mapping or {})
    inventory = None
    if all(selected_mapping[key] is not None for key in IDENTITY):
        inventory = FieldInventory(table_defaults or {}, descriptions or {}, selected_mapping)
    elif table_defaults or descriptions:
        raise ValueError("需要先选好表名和字段名列，才能按表补充信息")
    sample_columns = {*candidates["scan_sample"], selected_mapping["scan_sample"]}
    errors, warnings, preview_rows, rows = _validate_data(
        data, selected_mapping, candidates, normalized_defaults, old_label_columns, inventory,
    )
    metadata = _preview_metadata(filename, sheets, sheet, selected_header, normalized_defaults)
    if inventory:
        metadata["inventory"] = inventory.preview()
        metadata["inventory"]["missing_counts"] = {
            field: count for field, count in warnings.by_field.items() if field in governance.ASSET_FIELD_LABELS
        }
        for field in metadata["fields"]:
            field["required"] = field["key"] in IDENTITY
    return {
        **metadata,
        "columns": _column_samples(labels, data, sample_columns, selected_mapping["external_id"]),
        "mapping": selected_mapping, "mapping_candidates": candidates,
        "total_rows": len(data), "valid_rows": len(rows), "can_import": bool(rows) and not errors.count,
        "error_count": errors.count, "warning_count": warnings.count,
        "errors": errors.details, "warnings": warnings.details, "rows": preview_rows,
    }, rows
