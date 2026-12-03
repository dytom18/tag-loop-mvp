from __future__ import annotations

import io
import json
import unittest
from datetime import date, datetime
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from openpyxl import Workbook

from src.asset_governance import ASSET_FIELDS
from src.table_import import prepare_import


def workbook_bytes(workbook):
    stream = io.BytesIO()
    workbook.save(stream)
    return stream.getvalue()


def rewrite_first_worksheet(workbook, old_bytes, new_bytes):
    output = io.BytesIO()
    with ZipFile(io.BytesIO(workbook_bytes(workbook))) as old, ZipFile(output, "w", ZIP_DEFLATED) as new:
        for name in old.namelist():
            contents = old.read(name)
            if name == "xl/worksheets/sheet1.xml":
                contents = contents.replace(old_bytes, new_bytes)
            new.writestr(name, contents)
    return output.getvalue()


class TableImportTests(unittest.TestCase):
    def test_gb18030_csv_maps_normalized_headers_and_ignores_existing_label_and_samples(self):
        payload = (
            "　资产编号　；数据描述；盘点期；责任部门；分级标签；scan_sample\r\n"
            "00007；一条数据；第一期；运营部；L4 核心；原始样本\r\n"
        ).replace("；", ";").encode("gb18030")
        preview, rows = prepare_import(payload, "企业清单.CSV")

        self.assertTrue(preview["can_import"])
        self.assertEqual(preview["file_name"], "企业清单.CSV")
        self.assertEqual((preview["sheet"], preview["sheets"], preview["header_row"]), (None, [], 1))
        self.assertEqual(preview["mapping"]["external_id"], 0)
        self.assertEqual(preview["mapping"]["owner"], 3)
        self.assertEqual(preview["columns"][0], {"index": 0, "label": "资产编号", "sample": "00007"})
        self.assertEqual(rows[0]["external_id"], "00007")
        self.assertEqual(rows[0]["text"], "一条数据")
        self.assertEqual(rows[0]["source"], "")
        self.assertEqual(set(rows[0]["asset_context"]), {*ASSET_FIELDS, "inventory_round"})
        self.assertEqual(rows[0]["asset_context"]["owner"], "运营部")
        self.assertEqual(rows[0]["asset_context"]["scan_category"], "未识别")
        self.assertTrue(any("旧标签" in item["message"] for item in preview["warnings"]))
        self.assertNotIn("原始样本", json.dumps(preview["rows"], ensure_ascii=False))

    def test_authorized_sample_only_contributes_format_categories_and_a_placeholder(self):
        payload = (
            "编号,数据描述,盘点期,授权扫描类别,授权扫描样本,扫描样本\n"
            "A1,运营统计,Q1,已有类别,staff@example.test 13900001234,hidden@example.test\n"
        ).encode()
        preview, rows = prepare_import(payload, "samples.csv", mapping={"scan_sample": 4})
        self.assertTrue(preview["can_import"])
        self.assertEqual(preview["mapping_candidates"]["scan_sample"], [4, 5])
        self.assertEqual(preview["rows"][0]["values"]["scan_sample"], "已提供（仅识别格式）")
        self.assertEqual(rows[0]["asset_context"]["scan_category"], "已有类别、手机号、电子邮箱")
        for raw in ("staff@example.test", "13900001234", "hidden@example.test"):
            self.assertNotIn(raw, repr((preview, rows)))
        self.assertNotIn("scan_sample", rows[0])
        self.assertNotIn("scan_sample", rows[0]["asset_context"])

    def test_crm_example_keeps_source_and_scan_categories(self):
        path = Path(__file__).resolve().parents[1] / "examples/retail-crm-demo/07-企业原表导入示例.xlsx"
        preview, rows = prepare_import(path.read_bytes(), path.name, defaults={"inventory_round": "第一期"})
        self.assertTrue(preview["can_import"])
        self.assertEqual(preview["header_row"], 3)
        self.assertEqual(len(rows), 4)
        self.assertEqual({row["source"] for row in rows}, {"澄禾零售CRM"})
        by_id = {row["external_id"]: row["asset_context"] for row in rows}
        self.assertEqual(by_id["CRM-004"]["scan_category"], "电子邮箱")

    def test_duplicate_and_alternative_headers_wait_for_manual_mapping(self):
        payload = b"ID,ID,asset_id,description,inventory_round\n1,2,3,Orders,Q1\n"
        preview, rows = prepare_import(payload, "draft.csv")

        self.assertEqual(preview["mapping_candidates"]["external_id"], [0, 1, 2])
        self.assertIsNone(preview["mapping"]["external_id"])
        self.assertFalse(preview["can_import"])
        self.assertEqual(rows, [])
        self.assertEqual(preview["errors"][0]["row"], None)

        preview, rows = prepare_import(payload, "draft.csv", mapping={"external_id": 1})
        self.assertTrue(preview["can_import"])
        self.assertEqual(rows[0]["external_id"], "2")

    def test_ambiguous_columns_block_import_even_when_optional_or_defaulted(self):
        payload = (
            "id,text,inventory_round,盘点日期,scan_category,scan_categories\n"
            "1,Orders,Q1,Q2,手机号,身份证号\n"
        ).encode()
        defaults = {"inventory_round": "Q3"}
        preview, rows = prepare_import(payload, "ambiguous.csv", defaults=defaults)
        self.assertFalse(preview["can_import"])
        self.assertEqual(rows, [])
        self.assertEqual({(item["row"], item["field"]) for item in preview["errors"]},
                         {(None, "inventory_round"), (None, "scan_category")})
        self.assertEqual(preview["mapping_candidates"]["scan_category"], [4, 5])

        preview, rows = prepare_import(payload, "ambiguous.csv", defaults=defaults,
                                       mapping={"inventory_round": 2, "scan_category": 5})
        self.assertTrue(preview["can_import"])
        self.assertEqual(rows[0]["asset_context"]["inventory_round"], "Q1")
        self.assertEqual(rows[0]["asset_context"]["scan_category"], "身份证号")

    def test_person_is_not_automatically_used_as_responsible_department(self):
        payload = "资产编号,数据描述,盘点期,责任人\nA1,订单,Q1,张三\n".encode()
        preview, rows = prepare_import(payload, "owner.csv")
        self.assertTrue(preview["can_import"])
        self.assertIsNone(preview["mapping"]["owner"])
        self.assertEqual(preview["mapping_candidates"]["owner"], [])
        self.assertEqual(rows[0]["asset_context"]["owner"], "")

        preview, rows = prepare_import(payload, "owner.csv", mapping={"owner": 3})
        self.assertTrue(preview["can_import"])
        self.assertEqual(rows[0]["asset_context"]["owner"], "张三")

    def test_defaults_only_fill_blank_cells(self):
        payload = (
            "编号\t数据描述\t来源\t责任部门\t内容版本\n"
            "01\t一\t源 A\t部门 A\tr1\n"
            "02\t二\t\t\t\n"
        ).encode()
        defaults = {"source": "共用来源", "owner": "共用部门", "revision": "r2", "inventory_round": " Q1 "}
        preview, rows = prepare_import(payload, "defaults.csv", defaults=defaults)

        self.assertTrue(preview["can_import"])
        self.assertEqual(preview["defaults"]["inventory_round"], "Q1")
        self.assertEqual([row["source"] for row in rows], ["源 A", "共用来源"])
        self.assertEqual([row["asset_context"]["owner"] for row in rows], ["部门 A", "共用部门"])
        self.assertEqual([row["asset_context"]["revision"] for row in rows], ["r1", "r2"])
        self.assertEqual([row["asset_context"]["inventory_round"] for row in rows], ["Q1", "Q1"])
        self.assertIn("asset_path", preview["rows"][0]["missing_fields"])
        self.assertNotIn("owner", preview["rows"][1]["missing_fields"])

    def test_missing_inventory_round_stops_import_but_business_gaps_only_warn(self):
        payload = b"id,text\n1,Orders\n"
        preview, _ = prepare_import(payload, "draft.csv")
        self.assertFalse(preview["can_import"])
        self.assertIn("inventory_round", {item["field"] for item in preview["errors"]})

        preview, rows = prepare_import(payload, "draft.csv", defaults={"inventory_round": "Q1"})
        self.assertTrue(preview["can_import"])
        self.assertEqual(preview["valid_rows"], 1)
        self.assertEqual(rows[0]["asset_context"]["asset_path"], "")
        self.assertEqual(
            {item["field"] for item in preview["warnings"]},
            {"asset_path", "category", "purpose", "owner", "sharing", "revision"},
        )

    def test_checks_after_first_ten_and_uses_csv_physical_line_numbers(self):
        data = ["asset_id,description,inventory_round,comment", '1,"A\nsubtitle",Q1,']
        data.extend(f"{i},Row {i},Q1," for i in range(2, 11))
        data.extend([",,,", ",,,has notes", "4,Duplicate,Q1,", "=1+1,Formula,Q1,"])
        preview, rows = prepare_import("\n".join(data).encode(), "all.csv")

        self.assertFalse(preview["can_import"])
        self.assertEqual(preview["total_rows"], 13)
        self.assertEqual(preview["valid_rows"], len(rows))
        self.assertEqual(len(preview["rows"]), 10)
        self.assertEqual([item["row"] for item in preview["rows"]], [2, *range(4, 13)])
        self.assertEqual({item["row"] for item in preview["errors"]}, {6, 14, 15, 16})

    def test_limits_issue_details_while_counting_entire_file(self):
        data = "asset_id,description,inventory_round\n" + ",missing id,Q1\n" * 60
        preview, rows = prepare_import(data.encode(), "invalid.csv")
        self.assertEqual(preview["total_rows"], 60)
        self.assertEqual(preview["valid_rows"], 0)
        self.assertEqual(preview["error_count"], 60)
        self.assertEqual(len(preview["errors"]), 50)
        self.assertGreater(preview["warning_count"], 50)
        self.assertEqual(len(preview["warnings"]), 50)
        self.assertEqual(rows, [])

    def test_multiple_rounds_are_reported_before_confirmation(self):
        payload = b"id,text,inventory_round\n1,Orders,Q1\n2,Items,Q2\n"
        preview, _ = prepare_import(payload, "rounds.csv", defaults={"inventory_round": "Q1"})
        self.assertFalse(preview["can_import"])
        self.assertEqual({(item["row"], item["field"]) for item in preview["errors"]}, {(3, "inventory_round")})

    def test_selects_excel_worksheet_header_and_preserves_excel_values(self):
        workbook = Workbook()
        workbook.active.title = "说明"
        workbook.active.append(["不在此页导入"])
        data = workbook.create_sheet("资产清单")
        data.append(["以下为本次盘查资产"])
        data.append([])
        data.append([" 资产编号", "数据描述", "盘点日期", "内容版本"])
        data.append([7, "CRM", date(2026, 11, 30), 1.5])
        data["A4"].number_format = "000000"
        data.append(["000008", "订单", datetime(2026, 11, 30), 0])
        preview, rows = prepare_import(workbook_bytes(workbook), "多页.xlsx", sheet="资产清单", header_row=3)

        self.assertTrue(preview["can_import"])
        self.assertEqual(preview["sheets"], ["说明", "资产清单"])
        self.assertEqual((preview["sheet"], preview["header_row"]), ("资产清单", 3))
        self.assertEqual([row["row"] for row in preview["rows"]], [4, 5])
        self.assertEqual([row["external_id"] for row in rows], ["000007", "000008"])
        self.assertEqual([row["asset_context"]["inventory_round"] for row in rows], ["2026-11-30", "2026-11-30"])
        self.assertEqual([row["asset_context"]["revision"] for row in rows], ["1.5", "0"])
        json.dumps(preview)

    def test_csv_uses_explicit_header_after_preamble(self):
        payload = "盘查清单，2026\n\n资产编号;描述;盘点期\nA1;\"版本；含,逗号\";Q1\n".encode("utf-8-sig")
        preview, rows = prepare_import(payload, "preamble.csv", header_row=3)
        self.assertTrue(preview["can_import"])
        self.assertEqual(preview["rows"][0]["row"], 4)
        self.assertEqual(rows[0]["text"], "版本；含,逗号")

    def test_recognizes_standard_header_after_single_cell_description(self):
        workbook = Workbook()
        sheet = workbook.active
        sheet.append(["以下为本期盘点中的资产"])
        sheet.append(["资产编号", "数据描述", "盘点期", "申报类别"])
        sheet.append(["02", "订单", "Q1", "运营统计"])
        preview, rows = prepare_import(workbook_bytes(workbook), "原表.xlsx")
        self.assertTrue(preview["can_import"])
        self.assertEqual(preview["header_row"], 2)
        self.assertEqual(rows[0]["asset_context"]["category"], "运营统计")

    def test_empty_first_worksheet_returns_sheet_choices_for_manual_selection(self):
        workbook = Workbook()
        workbook.active.title = "空白"
        data = workbook.create_sheet("清单")
        data.append(["id", "text", "inventory_round"])
        data.append(["A", "库存", "Q1"])
        payload = workbook_bytes(workbook)

        preview, rows = prepare_import(payload, "empty first.xlsx")
        self.assertFalse(preview["can_import"])
        self.assertEqual(preview["sheets"], ["空白", "清单"])
        self.assertEqual(rows, [])
        preview, _ = prepare_import(payload, "empty first.xlsx", sheet="清单")
        self.assertTrue(preview["can_import"])

    def test_excel_formula_requires_values_only_for_mapped_fields(self):
        workbook = Workbook()
        sheet = workbook.active
        sheet.append(["资产编号", "数据描述", "盘点期", "备注"])
        sheet.append(["=1+1", "公式编号", "Q1", "=1+1"])
        sheet.append(["01", "=CONCAT(1,2)", "Q1", "=1+1"])
        sheet.append(["02", "库存", "Q1", "=1+1"])
        preview, rows = prepare_import(workbook_bytes(workbook), "formulas.xlsx")

        self.assertFalse(preview["can_import"])
        self.assertEqual({(item["row"], item["field"]) for item in preview["errors"]}, {
            (2, "external_id"), (3, "text"),
        })
        self.assertEqual([row["external_id"] for row in rows], ["02"])

    def test_excel_number_id_beyond_precision_is_rejected_but_text_id_is_preserved(self):
        workbook = Workbook()
        sheet = workbook.active
        sheet.append(["asset_id", "description", "inventory_round"])
        sheet.append([1234567890123456, "stored as number", "Q1"])
        sheet.append(["1234567890123456", "stored as text", "Q1"])
        preview, rows = prepare_import(workbook_bytes(workbook), "long IDs.xlsx")

        self.assertFalse(preview["can_import"])
        self.assertEqual({(item["row"], item["field"]) for item in preview["errors"]}, {(2, "external_id")})
        self.assertEqual([row["external_id"] for row in rows], ["1234567890123456"])

    def test_excel_number_id_with_custom_prefix_needs_actual_display_value_as_text(self):
        workbook = Workbook()
        sheet = workbook.active
        sheet.append(["asset_id", "description", "inventory_round"])
        sheet.append([42, "custom format", "Q1"])
        sheet["A2"].number_format = '"CRM-"00000'
        sheet.append(["CRM-00042", "as text", "Q1"])
        preview, rows = prepare_import(workbook_bytes(workbook), "prefixed.xlsx")
        self.assertFalse(preview["can_import"])
        self.assertEqual({(item["row"], item["field"]) for item in preview["errors"]}, {(2, "external_id")})
        self.assertEqual([row["external_id"] for row in rows], ["CRM-00042"])

    def test_excel_date_formatted_number_id_needs_actual_display_value_as_text(self):
        workbook = Workbook()
        sheet = workbook.active
        sheet.append(["asset_id", "description", "inventory_round"])
        sheet.append([46356, "date-formatted ID", date(2026, 11, 30)])
        sheet["A2"].number_format = "yyyymmdd"
        sheet.append(["20261130", "text ID", date(2026, 11, 30)])
        preview, rows = prepare_import(workbook_bytes(workbook), "date-formatted.xlsx")

        self.assertFalse(preview["can_import"])
        self.assertEqual({(item["row"], item["field"]) for item in preview["errors"]}, {(2, "external_id")})
        self.assertIn("显示值转成文本", preview["errors"][0]["message"])
        self.assertEqual([row["external_id"] for row in rows], ["20261130"])
        self.assertEqual(rows[0]["asset_context"]["inventory_round"], "2026-11-30")

    def test_excel_scientific_number_keeps_integral_zeros(self):
        workbook = Workbook()
        sheet = workbook.active
        sheet.append(["asset_id", "description", "inventory_round", "revision"])
        sheet.append(["A1", "Number", "Q1", 1e20])
        preview, rows = prepare_import(workbook_bytes(workbook), "numeric.xlsx")
        self.assertTrue(preview["can_import"])
        self.assertEqual(rows[0]["asset_context"]["revision"], "100000000000000000000")

    def test_padded_negative_excel_id_still_rejects_formula_prefix(self):
        workbook = Workbook()
        sheet = workbook.active
        sheet.append(["asset_id", "description", "inventory_round"])
        sheet.append([-17, "Negative", "Q1"])
        sheet["A2"].number_format = "00000"
        preview, rows = prepare_import(workbook_bytes(workbook), "negative.xlsx")
        self.assertFalse(preview["can_import"])
        self.assertEqual({(item["row"], item["field"]) for item in preview["errors"]}, {(2, "external_id")})
        self.assertEqual(rows, [])

    def test_invalid_format_and_selection_are_request_errors(self):
        payload = b"id,text,inventory_round\n1,row,Q1\n"
        cases = [
            (payload, "old.xls", {}),
            (payload, "macros.xlsm", {}),
            (b"not a zip", "broken.xlsx", {}),
            (b'id,text\n1,"unclosed', "broken.csv", {}),
            (payload, "data.csv", {"sheet": "Sheet"}),
            (payload, "data.csv", {"header_row": 0}),
            (payload, "data.csv", {"header_row": 999}),
            (payload, "data.csv", {"mapping": {"wrong": 0}}),
            (payload, "data.csv", {"mapping": {"external_id": 900}}),
            (payload, "data.csv", {"mapping": {"external_id": True}}),
            (payload, "data.csv", {"mapping": {"external_id": 0, "text": 0}}),
            (payload, "data.csv", {"defaults": {"scan_sample": "raw"}}),
            (payload, "data.csv", {"defaults": {"asset_path": "shared path"}}),
            (payload, "data.csv", {"defaults": {"owner": ["departments"]}}),
        ]
        for data, filename, kwargs in cases:
            with self.subTest(filename=filename, kwargs=kwargs), self.assertRaises(ValueError):
                prepare_import(data, filename, **kwargs)

    def test_declared_excel_dimension_cannot_truncate_real_columns(self):
        workbook = Workbook()
        sheet = workbook.active
        sheet.append(["id", "description", "inventory_round"])
        sheet.append(["A1", "Inventory", "Q1"])
        payload = rewrite_first_worksheet(workbook, b"A1:C2", b"A1:A1")
        preview, rows = prepare_import(payload, "dimension.xlsx")
        self.assertTrue(preview["can_import"])
        self.assertEqual(rows[0]["text"], "Inventory")

    def test_excel_unknown_cell_style_is_a_format_error(self):
        workbook = Workbook()
        sheet = workbook.active
        sheet.append(["id", "description", "inventory_round"])
        sheet.append([1, "Inventory", "Q1"])
        payload = rewrite_first_worksheet(workbook, b'<c r="A2" t="n">', b'<c r="A2" s="999" t="n">')
        with self.assertRaises(ValueError):
            prepare_import(payload, "invalid-style.xlsx")

    def test_2000_nonblank_data_rows_allowed_but_2001_rejected(self):
        payload = b"id,text,inventory_round\n" + "".join(f"{i},row,Q1\n\n" for i in range(2000)).encode()
        preview, _ = prepare_import(payload, "within.csv")
        self.assertTrue(preview["can_import"])
        self.assertEqual(preview["total_rows"], 2000)
        with self.assertRaises(ValueError):
            prepare_import(payload + b"last,row,Q1\n", "beyond.csv")

    def test_oversized_worksheet_exposes_choices_for_switching_to_a_valid_sheet(self):
        workbook = Workbook(write_only=True)
        large = workbook.create_sheet("超限")
        large.append(["盘点说明"])
        large.append(["id", "description", "inventory_round"])
        for i in range(2001):
            large.append([i, "库存", "Q1"])
        small = workbook.create_sheet("可用")
        small.append(["id", "description"])
        small.append(["A1", "库存"])
        payload = workbook_bytes(workbook)
        defaults = {"inventory_round": "Q1"}

        with self.assertRaises(ValueError) as caught:
            prepare_import(payload, "two sheets.xlsx", defaults=defaults)
        preview = getattr(caught.exception, "preview", None)
        self.assertIsNotNone(preview)
        self.assertFalse(preview["can_import"])
        self.assertEqual(preview["sheets"], ["超限", "可用"])
        self.assertEqual((preview["sheet"], preview["header_row"]), ("超限", 2))
        self.assertEqual(preview["defaults"], defaults)
        self.assertEqual(preview["columns"], [])
        self.assertEqual(preview["rows"], [])
        self.assertEqual(preview["error_count"], 1)
        self.assertIn("2000", preview["errors"][0]["message"])
        self.assertIn("inventory_round", {field["key"] for field in preview["fields"]})
        self.assertTrue(all(value is None for value in preview["mapping"].values()))
        self.assertFalse(any(preview["mapping_candidates"].values()))
        json.dumps(preview)

        preview, rows = prepare_import(payload, "two sheets.xlsx", sheet="可用", defaults=defaults)
        self.assertTrue(preview["can_import"])
        self.assertEqual([row["external_id"] for row in rows], ["A1"])

    def test_rejects_extra_columns_even_when_not_in_header(self):
        payload = b"id,text,inventory_round\n1,row,Q1" + b"," * (201 - 3)
        with self.assertRaises(ValueError):
            prepare_import(payload, "wide.csv")

    def test_rejects_large_upload_and_zip_expansion(self):
        with self.assertRaises(ValueError):
            prepare_import(b"x" * (8 * 1024 * 1024 + 1), "large.csv")

        workbook = Workbook()
        output = io.BytesIO()
        with ZipFile(io.BytesIO(workbook_bytes(workbook))) as old, ZipFile(output, "w", ZIP_DEFLATED) as new:
            for name in old.namelist():
                new.writestr(name, old.read(name))
            with new.open("large-part.xml", "w") as part:
                block = b"x" * (1024 * 1024)
                for _ in range(65):
                    part.write(block)
        with self.assertRaisesRegex(ValueError, "展开"):
            prepare_import(output.getvalue(), "large.xlsx")


if __name__ == "__main__":
    unittest.main()
