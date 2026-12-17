"""Local inference only. The planner can return a tool name, never executable arguments."""
import json
from pathlib import Path
from threading import Lock
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..reason_learning import ReasonLearner


class Observations(BaseModel):
    model_config = ConfigDict(extra="forbid")
    missing: list[Literal["category", "purpose", "owner", "sharing"]] = Field(default_factory=list, max_length=4)
    has_rule: bool = False
    policy_hits: int = Field(default=0, ge=0, le=6)
    previous: bool = False
    conflict: bool = False


class PlanRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tools: list[Literal["similar", "expand", "classify"]] = Field(min_length=2, max_length=3)
    context: Observations

    @field_validator("tools")
    @classmethod
    def distinct(cls, tools):
        if len(set(tools)) != len(tools):
            raise ValueError("工具不可重复")
        return tools


DESCRIPTIONS = {
    "similar": "查本库相似审核案例，帮助补充缺失条件或解释矛盾",
    "expand": "换一组关键词查制度，适合缺少明确条款时使用",
    "classify": "用行业模型交叉核对，适合信息完整、有适用规则时使用",
}


class LocalToolPlanner:
    def __init__(self, directory: Path):
        self.directory = directory
        self.lock = Lock()
        self.loaded = None

    def choose(self, request: PlanRequest):
        observations = request.context.model_dump()
        choices = dict(zip("ABC", request.tools))
        menu = "\n".join(f"{key}. {DESCRIPTIONS[value]}" for key, value in choices.items())
        messages = [
            {"role": "system", "content": "你是数据分级调查员。根据已查到的情况选择最有帮助的下一步。只回答选项字母。"},
            {"role": "user", "content": f"调查结果：{json.dumps(observations)}\n{menu}"},
        ]
        with self.lock:
            if self.loaded is None:
                if not self.directory.is_dir():
                    raise FileNotFoundError("本地规划模型未安装")
                self.loaded = ReasonLearner(self.directory.parent, self.directory)._load_base()
            torch, tokenizer, model, device = self.loaded
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(prompt + "答案：", return_tensors="pt").to(device)
            tokens = [tokenizer.encode(letter, add_special_tokens=False) for letter in choices]
            if any(len(item) != 1 for item in tokens) or len(set(t[0] for t in tokens)) != len(tokens):
                raise ValueError("当前分词器不支持单字母选项")
            with torch.inference_mode():
                model.eval()
                logits = model(**inputs, use_cache=False).logits[0, -1]
                scores = logits[[item[0] for item in tokens]]
                if not torch.isfinite(scores).all():
                    raise ValueError("模型输出无效")
                tool = request.tools[scores.argmax().item()]
        return {"model": self.directory.name, "tool": tool}
