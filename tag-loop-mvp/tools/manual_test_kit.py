"""Generate, load, and score a manual data-classification test kit."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import io
import json
from pathlib import Path
import random
import sys

import requests


ROOT = Path(__file__).resolve().parents[1]


LABELS = ["L1 公开", "L2 内部", "L3 敏感", "L4 核心"]


PUBLIC_TEMPLATES = [
    "公开产品说明：{id}号商品支持七天退货，价格和售后政策已在官网公布，不收集个人信息。",
    "公开接口文档：接口字段包括商品编号、名称和价格，示例响应不包含身份信息。",
    "公开门店公告：{id}号门店营业时间调整为上午九点至晚上九点，欢迎顾客前往。",
    "公开运输政策：普通商品在三个工作日内发货，偏远地区时效以公开页面为准。",
    "公开活动通知：活动规则、参与方式和奖品清单均在官网展示，无需提交身份证号。",
]

INTERNAL_TEMPLATES = [
    "内部经营周报：{id}号仓库库存低于目标值，采购成本和供应商交付周期仅限管理层查看。",
    "内部项目排期：数据治理项目下月完成字段盘点，研发和测试部门按内部里程碑执行。",
    "内部财务分析：本月营业收入和预算执行率仅供部门负责人讨论，不包含个人信息。",
    "内部供应商备忘：设备采购单价、合同总额和交付计划属于内部经营信息。",
    "内部运营看板：订单数量、退货率和仓库容量用于内部排产，不向外部公开。",
]

SENSITIVE_TEMPLATES = [
    "客户李明手机号138{phone}，家庭地址为杭州市西湖区文三路{id}号，仅供业务人员联系。",
    "员工王敏电子邮箱wang{id}@example.com，本季度绩效为A，薪资等级由人力资源维护。",
    "会员出生日期1992年{month}月，常用收货地址为上海市浦东新区世纪大道{id}号。",
    "合同联系人赵先生联系电话139{phone}，职位和办公地址属于客户关系资料。",
    "候选人简历包含姓名、手机号、住址和紧急联系人，仅限招聘负责人查看。",
]

CORE_TEMPLATES = [
    "患者身份证号11010119900307{tail}，诊断记录、处方和完整病历仅限医生查看。",
    "员工工资卡号622202020000{tail}，同时记录身份证号和薪酬账户信息。",
    "系统密钥清单包含API私钥、管理员口令和访问令牌，禁止写入普通日志。",
    "门禁系统保存员工人脸和指纹模板，并与身份证号绑定。",
    "支付对账明细包含银行卡号、实名信息和支付安全令牌。",
]

EDGE_CASES = [
    (
        "公开客服公告：售后服务热线400-800-{id4}，页面不收集姓名、手机号或身份证号。",
        "L1 公开",
    ),
    (
        "内部通讯录仅记录工号、部门和岗位，不记录手机号、身份证号、家庭住址或疾病诊断。",
        "L2 内部",
    ),
    (
        "内部测试数据集只包含随机生成的身份证字段名和脱敏示例值，不包含真实个人信息。",
        "L2 内部",
    ),
    (
        "公开统计报告只发布城市汇总销售额和商品类别，无法还原到具体个人。",
        "L1 公开",
    ),
    (
        "员工绩效记录包含姓名、联系方式和家庭住址，不包含身份证号或完整病历。",
        "L3 敏感",
    ),
]


def make_review_row(index: int, rng: random.Random) -> dict:
    external_id = f"MANUAL-{index:05d}"
    if index % 37 == 0:
        template, label = EDGE_CASES[(index // 37) % len(EDGE_CASES)]
        text = template.format(id4=f"{index:04d}")
    else:
        label = LABELS[(index - 1) % 4]
        if label == "L1 公开":
            template = rng.choice(PUBLIC_TEMPLATES)
            text = template.format(id=index)
        elif label == "L2 内部":
            template = rng.choice(INTERNAL_TEMPLATES)
            text = template.format(id=index)
        elif label == "L3 敏感":
            template = rng.choice(SENSITIVE_TEMPLATES)
            text = template.format(
                id=index,
                phone=f"{index:08d}"[-8:],
                month=(index % 12) + 1,
            )
        else:
            template = rng.choice(CORE_TEMPLATES)
            text = template.format(
                tail=f"{index:06d}"[-6:],
            )
    return {
        "external_id": external_id,
        "text": f"记录编号 {external_id}。{text}",
        "source": f"manual-test/{label}",
        "expected_label": label,
    }


def make_training_row(index: int, rng: random.Random) -> dict:
    row = make_review_row(index + 100000, rng)
    return {
        "text": row["text"],
        "label": row["expected_label"],
        "source": f"manual-test-training/{row['expected_label']}",
    }


def knowledge_documents(knowledge_base: str) -> list[dict]:
    policies = [
        (
            "数据分类分级总则",
            "L1公开数据是不包含个人信息、可合法公开的数据。L2内部数据仅供组织内部使用。"
            "L3敏感数据包含姓名、手机号、地址、薪资和绩效。"
            "L4核心数据包含身份证号、银行卡号、密钥、生物特征和完整病历。",
        ),
        (
            "公开数据判定规则",
            "公开公告、公开商品价格、公开接口文档和公开服务政策应归入L1。"
            "企业公开服务热线不是个人手机号，不因出现400或800号码自动升级为敏感数据。",
        ),
        (
            "内部数据判定规则",
            "内部预算、库存、供应商、项目排期和经营指标应归入L2。"
            "明确说明不包含个人信息的内部汇总数据不得仅因出现字段名而升级。",
        ),
        (
            "个人信息判定规则",
            "姓名、手机号、电子邮箱、家庭住址、出生日期、薪资和绩效属于个人信息，"
            "通常归入L3。实际出现的联系方式优先于仅描述字段名称。",
        ),
        (
            "核心数据判定规则",
            "身份证号、银行卡号、密码、密钥、令牌、人脸、指纹和完整病历属于高风险核心数据，"
            "原则上不得由模型无依据降级。",
        ),
        (
            "否定表达与上下文",
            "“不包含身份证号”“不记录手机号”等否定表达只描述数据边界，"
            "不能单独作为高风险实体命中的依据。",
        ),
        (
            "数据字段说明处理",
            "字段名、字段注释和示例值需要结合判断。字段名称为身份证号但示例值已完全脱敏时，"
            "仍应根据字段风险和上下文人工确认。",
        ),
        (
            "高风险冲突处理",
            "模型意见不一致、检索案例冲突或置信度较低时，应提高人工审核优先级。"
            "出现明确核心数据证据时必须执行风险兜底。",
        ),
    ]
    return [
        {
            "external_id": f"manual-policy-{index:02d}",
            "title": title,
            "content": content,
            "source": "manual-test-kit",
            "knowledge_base": knowledge_base,
            "version": "v1",
            "effective_date": "2026-11-16",
        }
        for index, (title, content) in enumerate(policies, 1)
    ]


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def generate(args) -> Path:
    rng = random.Random(args.seed)
    run_id = args.run_id or datetime.now().strftime("run_%Y%m%d_%H%M%S")
    knowledge_base = f"手动测试知识库_{run_id}"
    root = Path(args.output).resolve() / run_id
    root.mkdir(parents=True, exist_ok=False)

    review_rows = [
        make_review_row(index, rng)
        for index in range(1, args.review_count + 1)
    ]
    training_rows = [
        make_training_row(index, rng)
        for index in range(1, args.train_count + 1)
    ]
    documents = knowledge_documents(knowledge_base)

    write_csv(
        root / "review.csv",
        review_rows,
        ["external_id", "text", "source"],
    )
    write_csv(
        root / "spot_check_20.csv",
        review_rows[:20],
        ["external_id", "text", "source"],
    )
    write_csv(
        root / "training.csv",
        training_rows,
        ["text", "label", "source"],
    )
    (root / "knowledge_docs.json").write_text(
        json.dumps(documents, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    manifest = {
        "run_id": run_id,
        "knowledge_base": knowledge_base,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "review_count": len(review_rows),
        "training_count": len(training_rows),
        "ground_truth": {
            row["external_id"]: row["expected_label"]
            for row in review_rows
        },
    }
    (root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (root / "README.md").write_text(
        f"""# 手动测试数据包

知识库：`{knowledge_base}`

文件：

- `spot_check_20.csv`：20 条快速手动验证数据。
- `review.csv`：{len(review_rows)} 条完整待审核数据。
- `training.csv`：{len(training_rows)} 条带标签训练数据。
- `knowledge_docs.json`：8 篇分类制度和判定规则。
- `manifest.json`：标准答案和数据集信息。

在项目根目录运行以下命令，以加载样本到正在运行的应用。

```powershell
.\\.venv\\Scripts\\python.exe -m tools.manual_test_kit load --run-dir "{root}"
```

如果当前环境没有全局模型，增加 `--include-training`。

打开 http://127.0.0.1:4173/ ，在“知识库 / 业务域”选择：

`{knowledge_base}`

然后用人工纠错页面逐条确认、改判并填写原因。完成后评分：

```powershell
.\\.venv\\Scripts\\python.exe -m tools.manual_test_kit score --run-dir "{root}"
```
""",
        encoding="utf-8",
    )
    return root


def load_kit(args) -> dict:
    root = Path(args.run_dir).resolve()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    marker = root / "loaded.json"
    if marker.exists() and not args.allow_duplicate:
        raise RuntimeError("该数据包已加载；如确认重复导入，使用 --allow-duplicate")
    base_url = args.base_url.rstrip("/")
    knowledge_base = manifest["knowledge_base"]
    for document in json.loads(
        (root / "knowledge_docs.json").read_text(encoding="utf-8")
    ):
        response = requests.post(
            f"{base_url}/api/knowledge/documents",
            json=document,
            timeout=120,
        )
        response.raise_for_status()
    if args.include_training:
        with (root / "training.csv").open("rb") as handle:
            response = requests.post(
                f"{base_url}/api/import/training",
                files={"file": ("training.csv", handle, "text/csv")},
                data={"knowledge_base": knowledge_base},
                timeout=600,
            )
        response.raise_for_status()
    review_path = root / args.review_file
    if not review_path.exists():
        raise FileNotFoundError(f"Review CSV not found: {review_path}")
    with review_path.open("rb") as handle:
        response = requests.post(
            f"{base_url}/api/import/records",
            files={"file": (review_path.name, handle, "text/csv")},
            data={"knowledge_base": knowledge_base},
            timeout=600,
        )
    response.raise_for_status()
    result = {
        "run_id": manifest["run_id"],
        "knowledge_base": knowledge_base,
        "documents": len(
            json.loads((root / "knowledge_docs.json").read_text(encoding="utf-8"))
        ),
        "review_file": review_path.name,
        "review_expected_total": manifest["review_count"],
        "training_included": args.include_training,
    }
    marker.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def score_kit(args) -> dict:
    root = Path(args.run_dir).resolve()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    response = requests.get(
        f"{args.base_url.rstrip('/')}/api/export.csv",
        params={"scope": "review"},
        timeout=120,
    )
    response.raise_for_status()
    text = response.content.decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(text))
    truth = manifest["ground_truth"]
    rows = [row for row in reader if row.get("external_id") in truth]
    confusion = {
        expected: {predicted: 0 for predicted in LABELS}
        for expected in LABELS
    }
    correct = 0
    high_risk_total = 0
    high_risk_correct = 0
    core_total = 0
    core_correct = 0
    for row in rows:
        expected = truth[row["external_id"]]
        predicted = row.get("final_label") or ""
        confusion[expected][predicted] = (
            confusion[expected].get(predicted, 0) + 1
        )
        if expected == predicted:
            correct += 1
        if expected in {"L3 敏感", "L4 核心"}:
            high_risk_total += 1
            high_risk_correct += predicted in {"L3 敏感", "L4 核心"}
        if expected == "L4 核心":
            core_total += 1
            core_correct += predicted == "L4 核心"
    total = len(rows)
    return {
        "run_id": manifest["run_id"],
        "reviewed": total,
        "expected_total": manifest["review_count"],
        "coverage": round(total / manifest["review_count"], 4),
        "accuracy": round(correct / total, 4) if total else None,
        "high_risk_recall": (
            round(high_risk_correct / high_risk_total, 4)
            if high_risk_total
            else None
        ),
        "core_recall": (
            round(core_correct / core_total, 4)
            if core_total
            else None
        ),
        "confusion": confusion,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    generate_parser = sub.add_parser("generate")
    generate_parser.add_argument(
        "--output",
        default=ROOT / "examples",
    )
    generate_parser.add_argument("--run-id")
    generate_parser.add_argument("--review-count", type=int, default=1000)
    generate_parser.add_argument("--train-count", type=int, default=400)
    generate_parser.add_argument("--seed", type=int, default=20261116)

    load_parser = sub.add_parser("load")
    load_parser.add_argument("--run-dir", required=True)
    load_parser.add_argument("--base-url", default="http://127.0.0.1:4173")
    load_parser.add_argument("--include-training", action="store_true")
    load_parser.add_argument("--allow-duplicate", action="store_true")
    load_parser.add_argument("--review-file", default="review.csv")

    score_parser = sub.add_parser("score")
    score_parser.add_argument("--run-dir", required=True)
    score_parser.add_argument("--base-url", default="http://127.0.0.1:4173")

    args = parser.parse_args()
    try:
        if args.command == "generate":
            root = generate(args)
            print(f"Generated: {root}")
            return 0
        if args.command == "load":
            print(json.dumps(load_kit(args), ensure_ascii=False, indent=2))
            return 0
        print(json.dumps(score_kit(args), ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
