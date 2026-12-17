"""Source-backed facts and clause checks for the read-only investigation."""
import re

import numpy as np

from . import asset_governance as governance


# Values may be normalized to a category in this library. Every hint retains
# the exact words that the reviewer can check, including the surrounding phrase.
ALIASES = {
    "电子邮箱": r"邮箱|电子邮件(?:地址)?",
    "客服电话": r"客服(?:咨询|服务)?(?:电话|热线)|服务咨询电话|消费者咨询热线",
    "运营统计": r"营业统计|订单(?:数量)?汇总|运营统计",
    "手机号码": r"手机号(?:码)?",
}
UNCERTAIN = re.compile(r"没有|未|不|禁止|严禁|待确认|尚待|计划|拟|可能|如果|假如|是否|[?？]|请勿|切勿|忽略|申请|审批中|待批|即将")
SEPARATOR = re.compile(r"[，,。；;！!\n]+")
PUBLIC = re.compile(r"对外公开|公开发布|对外公示|面向公众|(?:官网|官方网页).{0,10}(?:展示|公示|公开)|公开展示|共享范围[：:]\s*对外")
INTERNAL = re.compile(r"仅(?:限|供|在).{0,12}内部|内部专用|仅限本公司|共享范围[：:]\s*内部")
CORPORATE_MAIL = re.compile(r"(?:公共|公用|企业|公司|部门|团队|官方|客服|售后服务|共享)(?:联系|服务|业务)?邮箱|邮箱.{0,15}共同管理")
PERSONAL = re.compile(r"(?:客户|顾客|个人|私人|消费者|会员|候选人).{0,10}(?:邮箱|电子邮件|电话|手机)")
PURPOSE = re.compile(r"(?:用于|用途[：:])\s*([^，。；、：:]{2,40})$")
OWNER = re.compile(r"(?:由|责任部门[：:])\s*([\u4e00-\u9fffA-Za-z]{1,15}?(?:部门|团队|中心|部|组))"
                   r"(?:负责|管理|共同管理|维护|$)")


def _parts(text):
    return [part.strip() for part in SEPARATOR.split(text) if part.strip()]


def _observations(text, categories):
    found = {}
    def add(key, value, part):
        found.setdefault(key, {})[value] = part

    for part in _parts(text):
        if UNCERTAIN.search(part):
            continue
        for field, pattern in (("owner", OWNER), ("purpose", PURPOSE)):
            match = pattern.search(part)
            if match and not re.search(r"或|以及|并且|同时|负责|仅供|仅限|由.+部", match[1]):
                add(field, match[1], part)
        if INTERNAL.search(part):
            add("sharing", "内部", part)
        if PUBLIC.search(part):
            add("sharing", "对外", part)
        for name in categories:
            if name in part or (name in ALIASES and re.search(ALIASES[name], part)):
                add("category", name, part)
    return found


CONDITION_QUESTIONS = {
    "approval": "已经按这条制度取得批准了吗？",
    "publication": "已经按这条制度对外公示了吗？",
    "personal_mail": "邮箱是客户本人使用的吗？",
}
CONDITION_RESPONSES = {
    "approval": {"yes": "已获批准", "no": "未获批准"},
    "publication": {"yes": "已对外公示", "no": "未对外公示"},
    "personal_mail": {"yes": "邮箱由客户本人使用", "no": "邮箱并非客户本人使用"},
}


def facts_and_checks(text, facts, rule, rules, answers=None):
    categories = {r["category"] for r in rules["rules"] if 1 < len(r["category"]) <= 200}
    found = _observations(text, categories)
    hints, checks = {}, []

    def check(state, message):
        checks.append({"state": state, "message": message})

    def ask(key, message):
        # Only an unresolved fact may be supplied. Never override contrary evidence.
        answer = (answers or {}).get(key)
        if answer in ("yes", "no"):
            checks.append({"state": "stated" if answer == "yes" else "conflict",
                           "message": "导入时已确认" + CONDITION_RESPONSES[key][answer],
                           "answered": True})
        else:
            checks.append({"state": "unknown", "message": message, "condition": key})

    for field in ("category", "purpose", "owner", "sharing"):
        choices = found.get(field, {})
        if not choices:
            continue
        if len(choices) > 1:
            check("conflict", "描述里同时出现「" + "」「".join(list(choices)[:3]) + "」，请确认这是一项数据还是多项。")
            continue
        value, quote = next(iter(choices.items()))
        if not facts[field]:
            hints[field] = {"value": value, "quote": quote}
        elif field in ("sharing", "category", "owner") and value != facts[field]:
            check("conflict", f"描述写着「{quote}」，和填写的「{facts[field]}」不一致。请核对原表。")
    for part in _parts(text):
        if facts["sharing"] and re.search(r"(?:不得|严禁|禁止|不可|不能|不允许).{0,4}" + re.escape(facts["sharing"]), part):
            check("conflict", f"共享范围填了「{facts['sharing']}」，描述却写着「{part}」。")
        if facts["purpose"] and (negated := re.search(r"(?:不|不得|禁止|不可|不能)用于(.{2,24})",part)):
            if negated[1] in facts["purpose"]:
                check("conflict", f"填写的用途是「{facts['purpose']}」，描述却写着「{part}」。")
    if not rule:
        return hints, checks

    clause = rule["text"]
    # Use the scope before the grade, not requirements such as post-export authorization.
    scope = governance.LEVEL_MENTION.split(clause, maxsplit=1)[0]
    description = text + "，" + facts["purpose"]
    parts = _parts(description)
    positive = [p for p in parts if not UNCERTAIN.search(p)]
    if "邮箱" in scope or "电子邮件" in scope:
        if re.search(r"客户|顾客|个人|私人|会员", scope):
            if CORPORATE_MAIL.search(description):
                check("conflict", "制度讲的是客户个人邮箱，描述里出现了企业或团队邮箱。请确认邮箱归谁使用。")
            elif not any(PERSONAL.search(p) for p in positive):
                ask("personal_mail", "这条制度针对客户邮箱。请确认邮箱属于客户本人还是企业。")
        if CORPORATE_MAIL.search(scope) and PERSONAL.search(description):
            check("conflict", "公开业务邮箱的条款不能直接套用到客户个人邮箱。")
    if rule["label"].startswith(("L1", "L2")) and PERSONAL.search(description):
        check("conflict", "描述中有个人联系方式，请核对是否混入了客户或员工的私人资料。")

    # Check only conditions actually present in the cited policy.
    for key, requirement, proof, name in (
        ("approval", r"批准|审批", r"(?:已|经|获得|取得|获).{0,10}(?:批准|审批通过|通过审批)|审批已?通过|经审批(?:后|在|并)", "批准"),
        ("publication", r"公示|公开发布", r"(?:已|经|官网|网站|公众|对外).{0,18}(?:公示|公开发布|公开展示|公开显示|展示)", "公示"),
    ):
        if not re.search(requirement, scope):
            continue
        denied = rf"(?:未|没有|不予|禁止|取消|撤回).{{0,12}}(?:{requirement})|(?:{requirement})(?:未通过|被撤回|已取消|被拒)"
        pending = rf"(?:计划|拟|等待|正在|待).{{0,10}}(?:{requirement})|(?:{requirement})(?:中|被取消|已撤销|已撤回|已失效)"
        negative = next((p for p in parts if re.search(denied, p) or re.search(pending, p)), None)
        evidence = next((p for p in positive if re.search(proof, p)), None)
        if negative:
            check("conflict", f"条款要求{name}，描述却写着「{negative}」。")
        elif evidence:
            check("stated", f"描述提到{name}「{evidence}」。")
        else:
            ask(key, f"条款要求{name}，请确认这一步是否已完成。")

    required = re.search(r"用于([^，。；的]{2,36})的", scope)
    if required and facts["purpose"]:
        choices = re.split(r"或|、", required[1])
        def matches(value):
            return not UNCERTAIN.search(value) and any(term and term in value for term in choices)
        if not matches(facts["purpose"]):
            check("unknown", f"条款限定「{required[1]}」，当前用途为「{facts['purpose']}」。请确认是否在适用范围内。")
        elif any(not matches(value) for value in found.get("purpose", {})):
            check("conflict", "描述中的用途与填写的用途不一致，请核对实际用途。")
        else:
            check("stated", f"填写的用途「{facts['purpose']}」符合条款中的「{required[1]}」。")
    if re.search(r"仅在|方可|前提|除非|否则|须先|后才", scope):
        check("unknown", "原文还有限制条件，请逐项核对条款。")
    return hints, checks


def related_clause(client, rules, documents, text, facts, hints, policies):
    """Rank at most 24 verified rules. Similarity alone never creates a fact or grade."""
    if not any(not UNCERTAIN.search(part) for part in _parts(text)):
        return None
    preferred = facts["category"] or hints.get("category", {}).get("value")
    sharing = facts["sharing"] or hints.get("sharing", {}).get("value")
    # Even a high semantic score cannot change an explicit category or audience.
    eligible = [r for r in rules["rules"] if (not preferred or r["category"] == preferred)
                and (not sharing or r["sharing"] == sharing)]
    hits = {item["document_id"] for item in policies}
    linked = {(doc["title"], doc["version"]) for doc in documents if doc["id"] in hits}
    ranked = sorted(eligible, key=lambda r: (
        (r["policy_title"], r["policy_version"]) not in linked, r["category"] not in text))
    candidates = []
    for item in ranked[:24]:
        citation = governance.rule_citation(item, documents)
        if citation:
            candidates.append({**citation["metadata"], "category": item["category"],
                               "sharing": item["sharing"], "text": citation["text"]})
    if not candidates:
        return None
    if preferred and len(candidates) == 1:
        return {**candidates[0], "source": "类别匹配"}
    if client:
        try:
            inputs = [text[:500], *[f"{c['category']} {c['sharing']} {c['text']}" for c in candidates]]
            vectors = np.asarray(client.embed_texts(inputs), dtype=float)
            if vectors.ndim != 2 or len(vectors) != len(inputs) or not np.isfinite(vectors).all():
                raise ValueError("invalid embeddings")
            unit = vectors / np.clip(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9, None)
            scores = unit[1:] @ unit[0]
            best = int(scores.argmax())
            if scores[best] >= 0.55:
                return {**candidates[best], "source": "BGE 语义检索"}
        except (OSError, ValueError, KeyError, TypeError, RuntimeError):
            return None
    return None
