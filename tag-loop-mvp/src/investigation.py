"""Read-only, bounded investigations. Only verified rules can supply a grade."""
import json
import logging
import re

from . import asset_governance as governance
from .investigation_evidence import facts_and_checks, related_clause
from .investigation_graph import Tools, run_investigation
from .local_engine import extract_evidence
from .sensitive_rules import extract_rule_entities

FIELDS = {"category": "类别", "purpose": "用途", "owner": "责任部门", "sharing": "共享范围"}
QUESTIONS = {"category": "这条数据具体是什么类别？", "purpose": "用它来做什么？",
             "owner": "哪个部门负责？", "sharing": "谁能看到这份数据？"}
DOMAINS = {"crm": "CRM|客服|客户|回访|门店|会员|订单", "hr": "员工|候选人|面试|招聘|薪资|人事|简历",
           "fin": "财务|预算|账单|银行|交易|报销|付款|薪资|发票"}
LOG = logging.getLogger(__name__)
UNKNOWN = {"未知", "待核实", "待确认", "待补充", "未填写", "不确定", "不清楚", "不知道", "-", "?", "？", "n/a"}


def _fact(value):
    value = (value or "").strip()
    return "" if value.lower() in UNKNOWN else value


def _inputs(db, payload):
    if not isinstance(payload, dict) or payload.keys() - {"knowledge_base", "text", "record_id", "facts"}:
        raise ValueError("请指定知识库和调查对象")
    kb = payload.get("knowledge_base")
    facts = payload.get("facts", {})
    if not isinstance(kb, str) or not kb.strip() or len(kb) > 200:
        raise ValueError("请选择知识库")
    kb = kb.strip()
    if not isinstance(facts, dict) or facts.keys() - FIELDS.keys() or any(
            not isinstance(v, str) or len(v) > 200 for v in facts.values()):
        raise ValueError("仅可补充类别、用途、责任部门和共享范围，每项最多 200 字")
    record_id = payload.get("record_id")
    context, baseline, external_id = {}, None, None
    text = payload.get("text")
    if "record_id" in payload:
        if "text" in payload or type(record_id) is not int or not 0 < record_id < 2**63:
            raise ValueError("请指定一条有效记录")
        row = db.execute("""
            SELECT text, external_id, machine_label, asset_context_json FROM records
            WHERE id=? AND knowledge_base=? AND split='review'
        """, (record_id, kb)).fetchone()
        if not row:
            raise LookupError("当前知识库找不到这条记录")
        text, external_id, baseline = row["text"], row["external_id"], row["machine_label"]
        context = json.loads(row["asset_context_json"] or "{}")
    elif not isinstance(text, str) or not text.strip() or len(text) > 4000:
        raise ValueError("请填写 1 到 4000 字的描述")
    current = {key: _fact(context.get(key)) for key in FIELDS}
    for key, value in facts.items():
        if current[key]:
            raise ValueError("已有信息不能在试算中改写")
        current[key] = _fact(value)
    return kb, text.strip(), current, context, external_id, baseline


def _history(store, kb, before, current, *, external_id=None, matches=None):
    ids = list(matches or {})
    if not external_id and not ids:
        return []
    selector = "external_id=?" if external_id else "id IN (" + ",".join("?" for _ in ids) + ")"
    args = [external_id] if external_id else ids
    with store.database() as db:
        rows = db.execute(f"""
            SELECT id, external_id, human_label, review_note, asset_context_json, text
            FROM records WHERE knowledge_base=? AND split='review' AND reviewed=1
            AND human_label IS NOT NULL AND review_action IS NOT 'inherited' AND id < ?
            AND {selector} ORDER BY id DESC LIMIT ?
        """, (kb, before or 2**63 - 1, *args, 1 if external_id else len(ids))).fetchall()
    cases = []
    for row in rows:
        previous = json.loads(row["asset_context_json"] or "{}")
        diff = governance.compare_review_context(current, previous)
        if not external_id:
            hit = matches[str(row["id"])]
            previous_category = previous.get("final_category") or previous.get("category")
            if current["category"] and previous_category:
                if current["category"] != previous_category:
                    continue
            elif not hit.get("bm25_rank") and (hit.get("vector_score") or 0) < 0.55:
                continue
        cases.append({"id": row["id"], "external_id": row["external_id"], "text": row["text"][:120],
                      "label": row["human_label"], "note": row["review_note"] or "",
                      "same": [FIELDS[d["field"]] for d in diff["same"]],
                      "changes": [f"{FIELDS[d['field']]} · 历史「{d['previous']}」，本次申报「{d['current']}」"
                                  for d in diff["different"]],
                      "pending": [f"{FIELDS[d['field']]} · 历史「{d['previous']}」，本次待确认"
                                  for d in diff["missing"] if d["previous"]]})
    if external_id:
        return cases[:1]
    return sorted(cases, key=lambda case: (-len(case["same"]), ids.index(str(case["id"]))))


def _rule(rules, docs, facts, warnings):
    if not facts["category"] or not facts["sharing"]:
        return None
    for rule in rules["rules"]:
        if (rule["category"], rule["sharing"]) != (facts["category"], facts["sharing"]):
            continue
        citation = governance.rule_citation(rule, docs)
        if not citation:
            warnings.append("规则引用的原文已变更或失效，不能用它定级。")
            return None
        if rule.get("manual_only"):
            warnings.append("这条制度还有条件要人工核实：" + rule["condition"])
        return {**citation["metadata"], "text": citation["text"], "label": rule["label"],
                "manual_only": bool(rule.get("manual_only")), "protection": rule["protection"]}
    warnings.append("没有匹配到已启用的规则。查到的制度段落只能供你核对。")
    return None


def _choose(client, options, observations, warnings):
    if client:
        try:
            plan = client.plan_investigation(options, observations)
            if plan["tool"] in options and isinstance(plan["model"], str):
                return plan["tool"], plan["model"]
        except Exception:
            LOG.warning("Investigation planner unavailable")
    warnings.append("本地千问不可用或返回无效选项，已按固定顺序查证。")
    return options[0], "备用顺序"


def _cross_check(client, description, warnings):
    profiles = [key for key, pattern in DOMAINS.items() if re.search(pattern, description, re.I)]
    results = []
    for profile in profiles[:2] or ["general"]:
        try:
            if not client:
                raise RuntimeError("no BGE")
            prediction = client.try_enterprise_heads(profile, description[:4000])
            if prediction["profile"] != profile or prediction["sensitivity"]["label"] not in ("L1", "L2", "L3", "L4"):
                raise ValueError("invalid classification")
            if any(prediction[key]["low_confidence"] for key in ("business_category", "sensitivity")):
                warnings.append("行业模型对类别或等级把握较低，请核对原文。")
            results.append(prediction)
        except Exception:
            warnings.append("行业模型暂不可用，未完成交叉核对。")
            break
    return results


def investigate(store, rag, client, payload, *, batch_label=None):
    with store.database() as db:
        db.execute("BEGIN")
        kb, text, facts, context, external_id, baseline = _inputs(db, payload)
        digest, _, rules, documents = governance.policy_scope(db, kb)
    scan = context.get("scan_category")
    answers = context.get("condition_answers") if context.get("condition_policy") == digest else None
    before = payload.get("record_id")
    warnings, steps, policies, models = [], [], [], []
    missing = {key: QUESTIONS[key] for key in FIELDS if not facts[key]}
    rule = _rule(rules, documents, facts, warnings)
    hints, checks = facts_and_checks(text, facts, rule, rules, answers)
    cases = _history(store, kb, before, facts, external_id=external_id)
    description = " ".join([text, *facts.values()]).strip()
    docs = {str(d["id"]): d for d in documents}

    def search(query, kind):
        try:
            hits = rag.search(query, kb, limit=6, kinds=[kind])
            return [hit for hit in hits[:6] if hit.get("kind") == kind and hit.get("knowledge_base") == kb]
        except Exception:
            warnings.append("检索服务暂不可用，部分依据可能缺失。")
            return []

    def find_policy(query):
        for hit in search(query, "policy"):
            doc = docs.get(str(hit.get("reference_id")))
            quote = hit.get("text", "")
            if not doc or not quote or quote not in doc["content"]:
                continue
            item = {"document_id": doc["id"], "title": doc["title"], "version": doc["version"], "text": quote}
            if item not in policies and len(policies) < 6:
                policies.append(item)

    find_policy(description)
    scope_status = "命中规则" if rule else "未找到有效规则"
    if "category" in missing or "sharing" in missing:
        scope_status = "等待确认类别和共享范围"
    steps.append({"tool": "verify", "by": "系统", "detail":
                  f"核对本库制度，{scope_status}，找到 {len(cases)} 条同编号历史记录。"})
    scan_rule = None
    conflict = any(check["state"] == "conflict" for check in checks)
    unresolved = any(check["state"] == "unknown" for check in checks)
    if scan and facts["category"] and scan != facts["category"]:
        conflict = True
        warnings.append(f"申报类别是「{facts['category']}」，扫描发现「{scan}」，请核对源数据。")
        scan_rule = _rule(rules, documents, {**facts, "category": scan}, [])
    signals = [*extract_evidence(description), *extract_rule_entities(description)]
    if rule and rule["label"][:2] in ("L1", "L2") and any(
            s.get("suggested_label") in ("L3 敏感", "L4 核心") for s in signals):
        conflict = True
        warnings.append("发现敏感内容，不能直接按低等级规则处理。")
    def choose(options):
        return _choose(client, options, {
            "missing": list(missing), "has_rule": bool(rule), "policy_hits": len(policies),
            "previous": bool(cases), "conflict": conflict,
        }, warnings)

    def similar():
        hits = search(description, "case")
        matches = {str(h.get("reference_id")): h for h in hits if str(h.get("reference_id")).isdigit()}
        for case in _history(store, kb, before, facts, matches=matches):
            if case["external_id"] and any(c["external_id"] == case["external_id"] for c in cases):
                continue
            if len(cases) < 2:
                cases.append(case)
        return f"查找同库相似案例，合计有 {len(cases)} 条历史记录可参考。", bool(cases)

    def expand():
        synonyms = {"邮箱": "电子邮件 身份核验", "电话": "热线 联系方式", "统计": "汇总 指标",
                    "招聘": "面试 简历", "工资": "薪酬 薪资"}
        extra = " ".join(v for k, v in synonyms.items() if k in description)
        count = len(policies)
        find_policy(f"{facts['category']} {facts['sharing']} {extra} 分级 保护 {text}")
        return f"换关键词查制度，新增 {len(policies) - count} 段可核对原文。"

    def classify():
        models.extend(_cross_check(client, description, warnings))
        grades = {m["sensitivity"]["label"] for m in models}
        mismatch = len(grades) > 1 or bool(rule and grades and grades != {rule["label"][:2]})
        if mismatch:
            warnings.append("模型与规则或不同模型的等级不一致，请逐条核对。")
        return f"用行业模型核对，收到 {len(models)} 份结果。", mismatch

    if (batch_label and rule and not rule["manual_only"] and not missing
            and not conflict and not unresolved and rule["label"] == batch_label):
        detail, _ = similar()
        steps.append({"tool": "similar", "by": "系统", "detail": detail})
        workflow = "direct"
    else:
        actions, conflict, workflow = run_investigation(
            Tools(choose, similar, expand, classify), missing=bool(missing),
            has_rule=bool(rule), has_cases=bool(cases), conflict=conflict,
        )
        steps.extend(actions)

    candidate = None
    if not rule and not conflict:
        candidate = related_clause(client, rules, documents, text, facts, hints, policies)
        if not candidate:
            category = facts["category"] or hints.get("category", {}).get("value")
            sharing = facts["sharing"] or hints.get("sharing", {}).get("value")
            if category and sharing and not any(
                r["category"] == category and r["sharing"] == sharing for r in rules["rules"]
            ):
                checks.append({"state": "unknown", "message":
                    f"本库没有「{category} / {sharing}」的启用规则，请核对制度，不能沿用其他共享范围的等级。"})
    if rule and cases and any(case["label"] != rule["label"] and len(case["same"]) == 4 for case in cases):
        conflict = True
        warnings.append("相同条件下的历史审核等级和当前规则不同，请检查制度是否变更。")
    if rule and baseline and baseline != rule["label"]:
        conflict = True
        warnings.append("原建议与申报类别匹配的规则不同，请核对申报信息和制度版本。")
    with store.database() as db:
        db.execute("BEGIN")
        if governance.policy_scope(db, kb)[0] != digest:
            raise governance.GovernanceConflict("调查过程中制度发生变化，请重新调查")
    status = ("needs_info" if missing else "conflict" if conflict else
              "reference" if rule and not rule["manual_only"] and not unresolved else "manual")
    return {"status": status, "knowledge_base": kb, "baseline": baseline, "review_required": True,
            "workflow": workflow,
            "suggestion": rule["label"] if status == "reference" else None,
            "questions": missing, "hints": hints, "checks": checks, "candidate": candidate,
            "rule": rule, "scan_rule": scan_rule, "policies": policies[:3], "cases": cases,
            "steps": steps, "warnings": list(dict.fromkeys(warnings)), "models": models}
