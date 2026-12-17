"""Controlled batch assistant. Answers supply facts, never grades or approvals."""
import json
import logging
from collections import Counter
from uuid import uuid4

from . import asset_governance as governance
from .investigation import FIELDS, QUESTIONS, _fact, _rule, investigate
from .investigation_evidence import CONDITION_QUESTIONS, facts_and_checks


def _apply_answers(members, answer, fields, policy):
    if not isinstance(answer, dict):
        raise ValueError("请重新核对问题")
    separate = answer.get("separate", {})
    if not isinstance(separate, dict) or separate.keys() - {str(i) for i in range(len(members))}:
        raise ValueError("请核对单独填写的记录")
    common = {k: v for k, v in answer.items() if k != "separate"}

    def validate(values):
        if not isinstance(values, dict) or values.keys() - fields.keys():
            raise ValueError("只能回答当前提出的问题")
        for value in values.values():
            if policy:
                if value not in ("yes", "no", ""):
                    raise ValueError("请选是、否或不确定")
            elif not isinstance(value, str) or len(value) > 200 or value.strip().startswith(("=", "+", "-", "@")):
                raise ValueError("补充内容请填写 200 字以内的普通文本")

    validate(common)
    for values in separate.values():
        validate(values)
    for i, row in enumerate(members):
        # An exception starts blank, even when the group has a default.
        values = separate.get(str(i), common)
        supplied = {k: v.strip() for k, v in values.items() if _fact(v)}
        if not supplied:
            continue
        asset = row["asset_context"]
        if policy:
            asset.update(condition_answers=supplied, condition_policy=policy)
        else:
            asset.update(supplied)


def prepare_questions(kb, rows, answers, scope):
    digest, _, rules, docs = scope
    questions = []
    cache = {}
    # A newly completed row must not join an already answered condition group.
    origins = {}
    # Re-evaluate the clause after supplying missing fields, before saving a batch.
    for stage in ("missing", "conditions"):
        groups = {}
        for row in rows:
            asset = row["asset_context"]
            facts = {key: _fact(asset[key]) for key in FIELDS}
            missing = {key: QUESTIONS[key] for key in FIELDS if not facts[key]}
            if bool(missing) != (stage == "missing"):
                continue
            clause, fields = "", missing
            if stage == "conditions":
                if asset["scan_category"] and asset["scan_category"] != facts["category"]:
                    continue
                pair = (facts["category"], facts["sharing"])
                if pair not in cache:
                    cache[pair] = _rule(rules, docs, facts, [])
                rule = cache[pair]
                if not rule:
                    continue
                clause = rule["text"]
                _, checks = facts_and_checks(row["text"], facts, rule, rules)
                if any(c["state"] == "conflict" for c in checks):
                    continue
                fields = {c["condition"]: CONDITION_QUESTIONS[c["condition"]] for c in checks if "condition" in c}
                if not fields:
                    continue
            table = asset["asset_path"].rpartition(".")[0]
            identity = facts["category"] or row["text"]
            key = governance.digest([kb, digest, row["source"], table, identity, asset["scan_category"],
                                     facts, stage, fields, origins.get(row["external_id"])])
            group = groups.setdefault(key, {
                "members": [], stage: fields, "clause": clause,
                "context": " · ".join(v for v in (row["source"], table, *facts.values()) if v),
            })
            group["members"].append(row)

        for key, group in groups.items():
            members = group.pop("members")
            token = governance.digest([key, members])
            answer = answers.get(token, {})
            _apply_answers(members, answer, group[stage],
                           digest if stage == "conditions" else None)
            if stage == "missing":
                separate = answer.get("separate", {})
                for i, member in enumerate(members):
                    origins[member["external_id"]] = (token, i if str(i) in separate else None)
                group["complete"] = all(_fact(row["asset_context"][k]) for row in members for k in group[stage])
            questions.append({
                **group, "key": token,
                "items": [{"id": r["external_id"], "text": r["text"][:100]} for r in members],
            })
    if answers.keys() - {q["key"] for q in questions}:
        raise ValueError("清单或制度已变化，请重新核对后再补充")
    return questions


def check_prediction(store, rag, client, row, prediction):
    fusion = prediction["fusion"]
    try:
        result = investigate(store, rag, client, {
            "knowledge_base": row["knowledge_base"], "record_id": row["id"],
        }, batch_label=prediction["label"])
        issues = [c["message"] for c in result["checks"] if c["state"] != "stated"]
        issues.extend(result["questions"].values())
        issues.extend(result["warnings"])
        confirmed = [c["message"] for c in result["checks"] if c.get("answered")]
        if confirmed:
            fusion["review_reasons"] = [*fusion.get("review_reasons", []), *confirmed]
        verified = (result["suggestion"] == prediction["label"] and
                    result["status"] == "reference" and not issues)
        summary = {
            "verified": verified, "steps": result["steps"], "issues": issues, "workflow": result["workflow"],
            "cases": result["cases"], "policy": result["rule"] or result["candidate"],
        }
    except governance.GovernanceConflict:
        raise
    except Exception:
        logging.getLogger(__name__).exception("Agent check unavailable for record %s", row["id"])
        summary = {"verified": False, "issues": ["查证未完成，请手工核对制度和历史记录。"]}
    fusion["agent"] = summary
    if not summary["verified"]:
        fusion.update(priority_level="P0", review_priority=1, recommended_action="逐条核对")
        reason = next(iter(summary["issues"]), "依据不足，请核对本库制度。")
        fusion["review_reasons"] = list(dict.fromkeys([reason, *fusion.get("review_reasons", [])]))


def plan(store, db, batch_id, kb):
    first = db.execute(
        """SELECT batch_id, knowledge_base, asset_context_json FROM records
           WHERE batch_id=? AND split='review' ORDER BY id LIMIT 1""", (batch_id,),
    ).fetchone()
    if not first or first["knowledge_base"] != kb or not json.loads(
            first["asset_context_json"] or "{}").get("agent_mode"):
        raise LookupError("当前知识库没有这个助手批次")
    scope = store._check_asset_policy(db, first)
    candidates = store._bulk_review_candidates(db, batch_id)
    tokens = store._bulk_review_tokens(db, candidates, checked_scope=scope)
    regular = [r for r in candidates if r["id"] in tokens]
    pending = waiting = 0
    snapshot = []
    for row in db.execute(
        """SELECT id, human_label, reviewed, machine_label, analysis_error FROM records
           WHERE batch_id=? AND split='review' ORDER BY id""", (batch_id,),
    ):
        if not row["reviewed"]:
            pending += 1
            if not row["machine_label"] and not row["analysis_error"]:
                waiting += 1
        snapshot.append((row["id"], row["human_label"], row["reviewed"], tokens.get(row["id"])))
    summary = {
        "batch_id": batch_id, "knowledge_base": kb,
        "waiting": waiting, "individual": pending - len(regular) - waiting,
        "regular": len(regular), "grades": dict(Counter(r["machine_label"] for r in regular)),
        "token": governance.digest([batch_id, kb, snapshot]),
    }
    return summary, regular


def finish(store, batch_id, payload, now):
    reviewer = payload.get("reviewer")
    if not isinstance(reviewer, str) or not reviewer.strip() or len(reviewer) > 100:
        raise ValueError("请填写审核人，最多 100 字")
    reviewer = reviewer.strip()
    updates = []
    with store.lock, store.database() as db:
        db.execute("BEGIN IMMEDIATE")
        summary, rows = plan(store, db, batch_id, payload.get("knowledge_base"))
        if summary["waiting"] or summary["individual"] or summary["token"] != payload.get("token"):
            raise governance.GovernanceConflict("还有待核对项或结果已变化，请刷新后再确认")
        bulk_id = uuid4().hex
        for row in rows:
            saved = store._save_record_review(db, row, row["machine_label"], "", reviewer, bulk_review_id=bulk_id)
            if saved["update_token"]:
                updates.append(saved["update_token"])
        governance.publish(db, batch_id, reviewer, now)
    return updates
