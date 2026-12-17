"""Normalize a database field list before running the standard asset checks."""
from __future__ import annotations

import re
import unicodedata

COLUMNS = {
    "table_name": ("表名", "table", "表名称", "数据表名", "数据表", "所属表", "表英文名", "物理表名"),
    "column_name": ("字段名", "field_name", "column", "field", "列名", "字段", "字段名称", "字段英文名", "物理字段名", "列名称"),
    "column_comment": ("字段注释", "column_comment", "field_comment", "column_description", "field_description",
                       "列注释", "列描述", "字段说明", "字段备注", "字段中文名", "字段含义", "注释", "comment"),
    "database_name": ("数据库名", "database", "database_name", "db_name", "table_catalog", "数据库", "所属数据库", "库名"),
    "schema_name": ("模式名", "schema", "table_schema", "模式名称", "所属模式", "模式"),
}
IDENTITY = ("table_name", "column_name")
GROUP_FIELDS = ("owner", "purpose", "sharing")

# Only translate complete known names or combinations. A field called
# phone_hash is not a phone number, and an arbitrary code is not a category.
NAMES = {
    "id": "编号", "name": "名称", "username": "用户名", "full_name": "姓名",
    "real_name": "真实姓名", "first_name": "名字", "last_name": "姓氏", "nickname": "昵称",
    "phone": "手机号", "mobile": "手机号", "phone_number": "手机号", "mobile_phone": "手机号",
    "mobile_no": "手机号", "tel": "联系电话", "telephone": "联系电话", "email": "电子邮箱",
    "e_mail": "电子邮箱", "email_address": "电子邮箱", "contact_email": "联系邮箱",
    "service_line": "客服电话", "service_phone": "客服电话", "hotline": "服务热线",
    "id_card": "身份证号", "id_card_no": "身份证号", "id_number": "证件号码",
    "address": "地址", "birthday": "出生日期", "birth_date": "出生日期", "gender": "性别",
    "password": "密码", "password_hash": "密码哈希值", "ip_address": "IP 地址",
    "salary": "薪资", "base_salary": "基本工资", "bonus": "奖金", "department": "部门",
    "position": "岗位", "hire_date": "入职日期", "bank_account": "银行账户", "bank_card": "银行卡号",
    "card_no": "卡号", "balance": "余额", "amount": "金额", "total_amount": "总金额",
    "quantity": "数量", "price": "价格", "status": "状态", "count": "数量", "date": "日期",
    "created_at": "创建时间", "create_time": "创建时间", "updated_at": "更新时间",
    "update_time": "更新时间", "login_time": "登录时间", "order_no": "订单编号",
    "order_count": "订单数量", "callback_note": "回访备注", "remark": "备注", "remarks": "备注",
}
PREFIXES = {"user": "用户", "customer": "客户", "client": "客户", "member": "会员",
            "employee": "员工", "emp": "员工", "staff": "员工", "dept": "部门",
            "department": "部门", "order": "订单", "product": "产品", "payment": "支付",
            "account": "账户", "store": "门店", "contact": "联系", "candidate": "候选人"}


def describe(name):
    if re.fullmatch(r"[\u3400-\u9fff]{2,}", name):
        return name
    normalized = unicodedata.normalize("NFKC", name)
    normalized = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", normalized)
    normalized = re.sub(r"[\s_-]+", "_", normalized).lower()
    if normalized in NAMES:
        return NAMES[normalized]
    prefix, _, rest = normalized.partition("_")
    if prefix in PREFIXES and rest in NAMES:
        return PREFIXES[prefix] + NAMES[rest]
    return ""


def _segment(value):
    return value.replace("%", "%25").replace(".", "%2E").replace("/", "%2F")


def _table_path(values, both_namespaces):
    parts = [values["table_name"]]
    if values["schema_name"] or (both_namespaces and values["database_name"]):
        parts.insert(0, values["schema_name"])
    if values["database_name"]:
        parts.insert(0, values["database_name"])
    name = ".".join(_segment(part) for part in parts)
    return (_segment(values["source"]) + "/" if values["source"] else "") + name


class FieldInventory:
    def __init__(self, table_defaults, descriptions, mapping):
        self.both_namespaces = all(mapping[key] is not None for key in ("database_name", "schema_name"))
        self.defaults = table_defaults
        self.edits = descriptions
        self.groups = {}
        self.entries = []
        self.editable = set()
        for values in table_defaults.values():
            if (not isinstance(values, dict) or values.keys() - set(GROUP_FIELDS)
                    or any(not isinstance(v, str) or len(v) > 500 for v in values.values())):
                raise ValueError("按表补充只支持责任部门、业务用途和共享范围，每项最多 500 字")
        if any(not isinstance(v, str) or len(v) > 500 for v in descriptions.values()):
            raise ValueError("补充的字段描述必须是 500 字以内的文本")

    def organize(self, number, values, defaults):
        """Explicit cell > per-table value > batch value. Changes apply only to this upload."""
        name = values["column_name"]
        # Use the source in the file for the editing key. Changing a batch
        # default must not move one table's settings onto another table.
        table = _table_path(values, self.both_namespaces)
        key = "table:" + table
        group = self.groups.setdefault(key, {"key": key, "label": table, "count": 0,
                                            "blank": dict.fromkeys(GROUP_FIELDS, 0)})
        group["count"] += 1
        shared = self.defaults.get(key, {})
        for field in GROUP_FIELDS:
            if not values[field]:
                group["blank"][field] += 1
                values[field] = shared.get(field, "").strip() or defaults.get(field, "")

        values["source"] = values["source"] or defaults.get("source", "")
        path = _table_path(values, self.both_namespaces) + "." + _segment(name)
        if not values["external_id"]:
            values["external_id"] = path
        if not values["asset_path"]:
            values["asset_path"] = path

        if values["text"]:
            origin = "original"
        elif values["column_comment"]:
            values["text"] = values["column_comment"]
            origin = "comment"
        else:
            self.editable.add(str(number))
            custom = self.edits.get(str(number), "").strip()
            values["text"] = custom or describe(name)
            origin = "edited" if custom else "suggested" if values["text"] else "unknown"

        self.entries.append({
            "row": number, "group": key, "field": name, "origin": origin,
            "description": values["text"][:500], "external_id": values["external_id"],
            "asset_path": values["asset_path"], **{field: values[field] for field in GROUP_FIELDS},
        })

    def preview(self):
        if self.defaults.keys() - self.groups.keys() or self.edits.keys() - self.editable:
            raise ValueError("补充项和当前表格不对应，请重新选择文件并核对列对应")
        return {"groups": list(self.groups.values()), "entries": self.entries}
