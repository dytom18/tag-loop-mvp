"""Versioned rules and publication state for structured asset inventories."""

from __future__ import annotations

import csv
import io
import json
import re
from hashlib import sha256

from .sensitive_rules import scan_sample_categories

ASSET_FIELDS = ("asset_path", "category", "purpose", "owner", "sharing", "revision", "scan_category")
ASSET_FIELD_LABELS = {
    "asset_path": "资产路径", "category": "数据类别", "purpose": "业务用途",
    "owner": "责任部门", "sharing": "共享范围", "revision": "内容版本",
}
RULE_FIELDS = ("category", "sharing", "label", "policy_title", "policy_version", "clause", "protection")
PROTECTION_DEFAULTS = {
    "L1 公开": "核对已批准的公开范围",
    "L2 内部": "核对内部访问权限和共享范围",
    "L3 敏感": "核对最小权限、共享审批及脱敏措施",
    "L4 核心": "核对严格访问审批、加密与操作审计",
}
CLAUSE_NUMBER = r"第[〇零一二三四五六七八九十百千\d]+条"
RULE_DECLARATION = re.compile(
    r"类别[：:]\s*([^；;\n]+)[；;]\s*共享范围[：:]\s*([^；;\n]+)[；;]"
    r"\s*级别[：:]\s*([^；;\n]+)[；;]\s*保护要求[：:]\s*([^；;。\n]+。?)"
)
LEVEL_MENTION = re.compile(r"(?<![A-Za-z0-9])L[1-4](?![A-Za-z0-9])", re.IGNORECASE)
MANUAL_CONDITION = re.compile(r"仅在|方可|才(?:能|允许|可|定)|后才|否则|前提|须先|应先|经[^，。；;]*(?:批准|审批|公示)")


class GovernanceConflict(ValueError):
    pass


def missing_asset_fields(asset):
    return [field for field in ASSET_FIELD_LABELS if not str(asset.get(field) or "").strip()]


def apply_schema(connection):
    connection.execute("""
        CREATE TABLE IF NOT EXISTS asset_rule_sets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            knowledge_base TEXT NOT NULL,
            version TEXT NOT NULL,
            rules_json TEXT NOT NULL,
            UNIQUE(knowledge_base, version)
        )
    """)
    connection.execute("""
        CREATE TABLE IF NOT EXISTS asset_batches (
            batch_id TEXT PRIMARY KEY,
            inventory_round TEXT NOT NULL,
            policy_digest TEXT NOT NULL,
            rule_version TEXT,
            published_at TEXT,
            published_by TEXT
        )
    """)
    connection.execute("""
        CREATE INDEX IF NOT EXISTS idx_asset_previous
        ON records(knowledge_base, external_id, id DESC) WHERE asset_context_json IS NOT NULL
    """)


def inventory_columns(fieldnames):
    headers = {name.strip().lower(): name for name in (fieldnames or [])}
    if "asset_path" not in headers and "inventory_round" not in headers:
        return {}
    required = ("asset_path", "inventory_round")
    missing = [field for field in required if field not in headers]
    if missing:
        raise ValueError(f"资产盘点模板缺少列：{', '.join(missing)}")
    return {
        field: headers[field]
        for field in (*ASSET_FIELDS, "inventory_round", "scan_sample")
        if field in headers
    }


def read_inventory_row(row, columns, number):
    values = {field: (row.get(columns.get(field, "")) or "").strip()
              for field in (*ASSET_FIELDS, "inventory_round")}
    if not values["asset_path"] or not values["inventory_round"]:
        raise ValueError(f"第 {number} 行请填写资产路径和盘点期")
    if any(len(value) > 500 for value in values.values()):
        raise ValueError(f"第 {number} 行资产信息单列不能超过 500 字符")
    sample = (row.get(columns.get("scan_sample", "")) or "").strip()
    if len(sample) > 2000:
        raise ValueError(f"第 {number} 行扫描样本最多 2000 字符")
    if sample:
        categories = scan_sample_categories(sample) or ["未识别"]
        if values["scan_category"]:
            categories.insert(0, values["scan_category"])
        values["scan_category"] = "、".join(dict.fromkeys(categories))
    return values


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def active_rules(connection, knowledge_base):
    row = connection.execute(
        "SELECT version, rules_json FROM asset_rule_sets WHERE knowledge_base = ? ORDER BY id DESC LIMIT 1",
        (knowledge_base,),
    ).fetchone()
    return {"version": row["version"], "rules": json.loads(row["rules_json"])} if row else {
        "version": None, "rules": [],
    }


def active_documents(connection, knowledge_base):
    return connection.execute(
        """
        SELECT id, title, version, content, effective_date, suggested_label
        FROM knowledge_documents
        WHERE knowledge_base = ? AND status = 'active'
          AND (effective_date IS NULL OR effective_date = '' OR effective_date <= date('now', 'localtime'))
        ORDER BY id
        """,
        (knowledge_base,),
    ).fetchall()


def policy_scope(connection, knowledge_base):
    prompt = connection.execute(
        "SELECT version FROM prompt_versions WHERE is_active = 1 ORDER BY id DESC LIMIT 1",
    ).fetchone()
    rule_set = active_rules(connection, knowledge_base)
    documents = active_documents(connection, knowledge_base)
    version = prompt["version"] if prompt else "builtin"
    fingerprint = digest([version, rule_set, [dict(doc) for doc in documents]])
    return fingerprint, version, rule_set, documents


def rule_citation(rule, documents):
    matches = [doc for doc in documents if doc["title"] == rule["policy_title"]
               and doc["version"] == rule["policy_version"] and rule["clause"] in doc["content"]]
    if len(matches) != 1:
        return None
    doc = matches[0]
    return {
        "kind": "policy", "text": rule["clause"],
        "metadata": {
            "document_id": doc["id"], "title": doc["title"], "version": doc["version"],
            "content_sha256": sha256(doc["content"].encode("utf-8")).hexdigest(),
        },
    }


def save_rules(connection, knowledge_base, version, contents, labels):
    reader = csv.DictReader(io.StringIO(contents))
    if not set(RULE_FIELDS).issubset(reader.fieldnames or ()):
        raise ValueError("规则文件缺少列，请使用规则表模板")
    return _save_rule_rows(connection, knowledge_base, version, reader, labels,
                           active_documents(connection, knowledge_base))


def _save_rule_rows(connection, knowledge_base, version, rows, labels, documents):
    if not knowledge_base or not version or len(version) > 120:
        raise ValueError("请选择知识库并填写规则版本")
    rules = []
    pairs = set()
    for number, source in enumerate(rows, start=2):
        rule = {field: (source.get(field) or "").strip() for field in RULE_FIELDS}
        if not all(rule.values()) or any(len(value) > 1000 for value in rule.values()):
            raise ValueError(f"规则表第 {number} 行存在空字段或超过 1000 字符")
        key = (rule["category"], rule["sharing"])
        if key in pairs or rule["label"] not in labels:
            raise ValueError(f"规则表第 {number} 行的类别和共享范围重复，或级别无效")
        if not rule_citation(rule, documents):
            raise ValueError(f"规则表第 {number} 行必须引用唯一的有效制度及原文")
        if source.get("manual_only") is True:
            rule.update(manual_only=True, condition=source["condition"])
        pairs.add(key)
        rules.append(rule)
    if not 1 <= len(rules) <= 2000:
        raise ValueError("每份规则表需要 1 至 2000 条规则")
    raw = json.dumps(rules, ensure_ascii=False, sort_keys=True)
    existing = connection.execute(
        "SELECT rules_json FROM asset_rule_sets WHERE knowledge_base = ? AND version = ?",
        (knowledge_base, version),
    ).fetchone()
    if existing and (existing["rules_json"] != raw or active_rules(connection, knowledge_base)["version"] != version):
        raise GovernanceConflict("该版本已有不同规则，请使用新版本号")
    if not existing:
        connection.execute(
            "INSERT INTO asset_rule_sets(knowledge_base, version, rules_json) VALUES (?, ?, ?)",
            (knowledge_base, version, raw),
        )
    return {"version": version, "count": len(rules)}


def rule_drafts(connection, knowledge_base, labels):
    if not knowledge_base:
        raise ValueError("请选择知识库")
    scope, _, _, documents = policy_scope(connection, knowledge_base)
    snapshot = digest([scope, labels])
    levels = {label.split()[0]: label for label in PROTECTION_DEFAULTS if label in labels}
    custom_levels = [label for label in labels if label not in PROTECTION_DEFAULTS and LEVEL_MENTION.match(label)]
    drafts = []
    for document in documents:
        clauses = re.split(
            rf"\n[ \t\r　]*\n|\n(?=[ \t　]*(?:{CLAUSE_NUMBER}|类别[：:]))",
            document["content"],
        )
        for clause in map(str.strip, clauses):
            mentions = list(LEVEL_MENTION.finditer(clause))
            if not mentions and not re.match(CLAUSE_NUMBER, clause):
                continue
            body = re.sub(rf"^{CLAUSE_NUMBER}[\s、.．:：]*", "", clause).strip()
            declaration = RULE_DECLARATION.fullmatch(body)
            codes = {match.group().upper() for match in mentions}
            label = levels.get(next(iter(codes)), "") if len(codes) == 1 else ""
            if any(custom in clause for custom in custom_levels):
                label = ""
            if declaration:
                category, sharing, specified, protection = (part.strip() for part in declaration.groups())
                if not label or specified not in (label, label.split()[0]):
                    label = ""
                manual_only = not label or bool(MANUAL_CONDITION.search(body))
                condition = body if manual_only else f"类别为「{category}」，共享范围为「{sharing}」"
            else:
                manual_only = True
                grade = LEVEL_MENTION.search(body)
                condition = body[:grade.start()].strip() if grade else body
                condition = re.sub(r"[，,；;\s]*(?:按|定为|划为|列为|归为|属于|分为)\s*$", "", condition)
                condition = condition.strip("，,；; ") or body
                category = condition.rpartition("的")[2].strip("，,、；;。 ") if grade else ""
                sharing = "内部" if "内部" in condition else (
                    "对外" if re.search(r"对外|官网.*(?:公示|公开发布)", condition) else ""
                )
                tail = re.split(r"[，,；;。]", body[grade.end():], maxsplit=1) if grade else []
                protection = tail[1].strip() if len(tail) > 1 else ""
            draft = {
                "id": digest([document["id"], document["version"], clause]),
                "category": category, "sharing": sharing, "label": label, "clause": clause,
                "policy_title": document["title"], "policy_version": document["version"],
                "protection": protection, "condition": condition, "manual_only": manual_only,
                "blocked_reason": "",
            }
            if not label:
                draft["blocked_reason"] = "原文没有唯一明确的级别，请人工核对制度"
            elif len(clause) > 1000:
                draft["blocked_reason"] = "条款超过 1000 字，请整理成独立条款后再生成"
            elif not rule_citation(draft, documents):
                draft["blocked_reason"] = "制度标题和版本无法唯一对应原文"
            drafts.append(draft)
    return {"snapshot": snapshot, "drafts": list({draft["id"]: draft for draft in drafts}.values())}


def activate_rule_drafts(connection, knowledge_base, version, snapshot, selected, labels):
    if not isinstance(selected, list) or not 1 <= len(selected) <= 2000:
        raise ValueError("请勾选 1 至 2000 条规则草稿")
    current = rule_drafts(connection, knowledge_base, labels)
    if snapshot != current["snapshot"]:
        raise GovernanceConflict("制度或规则已变化，请重新生成草稿后核对")
    by_id = {draft["id"]: draft for draft in current["drafts"]}
    rules = []
    for choice in selected:
        if not isinstance(choice, dict) or not isinstance(choice.get("id"), str):
            raise ValueError("草稿选择无效")
        draft = by_id.get(choice["id"])
        if not draft or draft["blocked_reason"]:
            raise ValueError("所选草稿无法启用，请核对并重新选择")
        rule = dict(draft)
        if rule["manual_only"]:
            for field in ("category", "sharing", "protection"):
                value = choice.get(field, rule[field])
                if not isinstance(value, str):
                    raise ValueError("规则字段必须为文本")
                rule[field] = value
        rules.append(rule)
    return _save_rule_rows(connection, knowledge_base, version, rules, labels,
                           active_documents(connection, knowledge_base))


def reuse_published_assets(connection, batch_id, knowledge_base):
    """Match only the latest published occurrence of a stable asset ID."""
    return connection.execute(
        """
        SELECT current.id, current.asset_context_json, previous.batch_id, previous.human_label,
               previous.reviewed_at, previous.reviewer, previous.review_note,
               previous.prompt_version, previous.fusion_json,
               previous.asset_context_json AS previous_context
        FROM records AS current
        JOIN records AS previous ON previous.id = (
            SELECT candidate.id
            FROM records AS candidate JOIN asset_batches AS history ON candidate.batch_id = history.batch_id
            WHERE candidate.knowledge_base = ? AND candidate.external_id = current.external_id
              AND candidate.asset_context_json IS NOT NULL AND history.published_at IS NOT NULL
            ORDER BY history.published_at DESC, candidate.id DESC LIMIT 1
        )
        WHERE current.batch_id = ?
          AND json_extract(previous.asset_context_json, '$.fingerprint')
            = json_extract(current.asset_context_json, '$.fingerprint')
          AND COALESCE(json_extract(current.asset_context_json, '$.revision'), '') != ''
          AND COALESCE(json_extract(current.asset_context_json, '$.asset_path'), '') != ''
          AND COALESCE(json_extract(current.asset_context_json, '$.category'), '') != ''
          AND COALESCE(json_extract(current.asset_context_json, '$.purpose'), '') != ''
          AND COALESCE(json_extract(current.asset_context_json, '$.owner'), '') != ''
          AND COALESCE(json_extract(current.asset_context_json, '$.sharing'), '') != ''
        """,
        (knowledge_base, batch_id),
    ).fetchall()


def compare_review_context(current, previous):
    comparison = {"same": [], "different": [], "missing": []}
    for field in ("category", "purpose", "sharing", "owner"):
        old, new = previous.get(field, ""), current.get(field, "")
        if field == "category":
            old = previous.get("final_category") or old
            new = current.get("final_category") or new
        group = "missing" if not old or not new else "same" if old == new else "different"
        comparison[group].append({"field": field, "previous": old, "current": new})
    return comparison


def publish(connection, batch_id, publisher, now):
    batch = connection.execute("SELECT * FROM asset_batches WHERE batch_id = ?", (batch_id,)).fetchone()
    if not batch:
        raise LookupError("资产批次不存在")
    if batch["published_at"]:
        return dict(batch)
    rows = connection.execute(
        """SELECT id, knowledge_base, reviewed, human_label, machine_label, asset_context_json, fusion_json
           FROM records WHERE batch_id = ? ORDER BY id""", (batch_id,),
    ).fetchall()
    if not rows or any(not row["reviewed"] or not row["human_label"] for row in rows):
        raise GovernanceConflict("请先确认全部资产的最终级别")
    if policy_scope(connection, rows[0]["knowledge_base"])[0] != batch["policy_digest"]:
        raise GovernanceConflict("规则或制度已变更，请按新口径重新导入盘点清单")
    for row in rows:
        context = json.loads(row["asset_context_json"])
        if not context.get("protection_action"):
            fusion = json.loads(row["fusion_json"] or "{}")
            rule = fusion.get("asset_rule") or {}
            action = rule.get("protection") if rule.get("label", row["machine_label"]) == row["human_label"] else None
            context["protection_action"] = action or PROTECTION_DEFAULTS.get(row["human_label"], "请责任部门检查数据访问和使用限制")
            context["protection_status"] = "pending"
            connection.execute(
                "UPDATE records SET asset_context_json = ? WHERE id = ?",
                (json.dumps(context, ensure_ascii=False), row["id"]),
            )
    connection.execute(
        "UPDATE asset_batches SET published_by = ?, published_at = ? WHERE batch_id = ?",
        (publisher, now, batch_id),
    )
    return {**dict(batch), "published_by": publisher, "published_at": now}
