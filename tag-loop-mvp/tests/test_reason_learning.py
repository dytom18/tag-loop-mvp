from hashlib import sha256
from importlib.util import find_spec
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.reason_learning import ReasonLearner, ReasonLearningError, _evidence_fields


EXAMPLES = [
    {"text": "公开课报名日期", "label": "L1", "reason": "活动信息公开"},
    {"text": "客户联系记录", "label": "L3", "reason": "包含个人联系方式"},
    {"text": "内部会议纪要", "label": "L2", "reason": "只供员工内部查阅"},
]


class ReasonLearnerTest(unittest.TestCase):
    @staticmethod
    def write_sample_base(folder):
        folder.mkdir()
        for name, contents in {
            "config.json": b'{"model_type":"qwen2"}',
            "tokenizer.json": b'{"version":"1.0"}',
            "tokenizer_config.json": b'{"chat_template":"a"}',
            "model.safetensors": b"example model weights",
        }.items():
            (folder / name).write_bytes(contents)

    @patch.object(ReasonLearner, "_dependencies_available", return_value=True)
    def test_new_adapter_loads_when_identical_base_files_have_different_times(self, _available):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            original = root / "original"
            self.write_sample_base(original)
            learner = ReasonLearner(root / "adapters", original)
            with patch.object(learner, "_fit", return_value=({}, b"sample weights")):
                self.assertTrue(learner.train("采购", EXAMPLES)["ready"])
            metadata, _ = learner._read_checkpoint("采购")
            self.assertEqual(metadata["format"], 2)

            copied = root / "on-other-computer"
            shutil.copytree(original, copied)
            for path in copied.iterdir():
                os.utime(path, (1_700_000_000, 1_700_000_000))
            imported = ReasonLearner(root / "adapters", copied)
            self.assertTrue(imported.status("采购")["ready"])
            with patch.object(imported, "_generate", return_value="已按制度核对"):
                self.assertEqual(imported.generate("采购", EXAMPLES[0]), "已按制度核对")

            # A tokenizer setting affects generation even with unchanged weights.
            (copied / "tokenizer_config.json").write_bytes(b'{"chat_template":"b"}')
            self.assertEqual(imported.status("采购")["error_code"], "base_model_changed")
            with self.assertRaises(ReasonLearningError) as changed:
                imported.generate("采购", EXAMPLES[0])
            self.assertEqual(changed.exception.code, "base_model_changed")

    @patch.object(ReasonLearner, "_dependencies_available", return_value=True)
    def test_legacy_adapter_keeps_its_original_compatibility_check(self, _available):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            base = root / "base"
            self.write_sample_base(base)
            stamps = []
            for name in ("config.json", "tokenizer.json", "model.safetensors"):
                stat = (base / name).stat()
                stamps.append((name, stat.st_size, stat.st_mtime_ns))
            signature = sha256(json.dumps(stamps).encode("utf-8")).hexdigest()
            learner = ReasonLearner(root / "adapters", base)
            metadata = {"format": 1, "knowledge_base": "采购", "base_signature": signature}
            learner._write_checkpoint("采购", metadata, b"sample weights")
            self.assertTrue(learner.status("采购")["ready"])
            with patch.object(learner, "_generate", return_value="旧版理由"):
                self.assertEqual(learner.generate("采购", EXAMPLES[0]), "旧版理由")
            os.utime(base / "config.json", (1_700_000_000, 1_700_000_000))
            self.assertEqual(learner.status("采购")["error_code"], "base_model_changed")
            self.assertEqual(learner._read_checkpoint("采购")[0], metadata)

    def test_untrained_and_missing_model_have_distinct_errors(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            learner = ReasonLearner(root / "adapters", root / "missing")
            self.assertFalse(learner.status("采购")["ready"])
            with self.assertRaises(ReasonLearningError) as untrained:
                learner.generate("采购", EXAMPLES[0])
            self.assertEqual(untrained.exception.code, "not_trained")
            with self.assertRaises(ReasonLearningError) as missing:
                learner.train("采购", EXAMPLES)
            self.assertEqual(missing.exception.code, "base_model_missing")

    def test_duplicate_and_blank_reviews_do_not_meet_the_minimum(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            learner = ReasonLearner(root / "adapters", root / "missing")
            first = EXAMPLES[0]
            samples = [first, {**first, "reason": "重复审阅"}, {**EXAMPLES[1], "reason": " "}]
            with self.assertRaises(ReasonLearningError) as insufficient:
                learner.train("采购", samples)
            self.assertEqual(insufficient.exception.code, "insufficient_samples")
            self.assertFalse((root / "adapters").exists())

    def test_same_description_with_distinct_purposes_counts_as_distinct_evidence(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            learner = ReasonLearner(root / "adapters", root / "missing")
            purposes = ("公开招聘公告", "内部成本核对", "客户售后记录")
            samples = [{**EXAMPLES[0], "purpose": purpose} for purpose in purposes]
            with self.assertRaises(ReasonLearningError) as missing:
                learner.train("采购", samples)
            self.assertEqual(missing.exception.code, "base_model_missing")

    def test_rule_title_version_and_excerpt_are_preserved_without_target_reason(self):
        evidence = {
            **EXAMPLES[0],
            "policy_references": [{
                "metadata": {"title": "资产分级制度", "version": "v2"},
                "text": "公开发布的活动信息为公开级。",
            }],
        }
        fields = _evidence_fields(evidence)
        self.assertEqual(fields["制度参考"], ["资产分级制度 v2 公开发布的活动信息为公开级。"])
        self.assertNotIn(EXAMPLES[0]["reason"], str(fields))

    def test_failed_publish_preserves_previous_complete_adapter(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            learner = ReasonLearner(root / "adapters", root / "missing")
            domain = "采购"
            metadata = {"format": 1, "knowledge_base": domain, "sample_count": 3}
            learner._write_checkpoint(domain, metadata, b"existing adapter")
            with patch("src.reason_learning.os.replace", side_effect=OSError("file locked")):
                with self.assertRaises(OSError):
                    learner._write_checkpoint(domain, {**metadata, "sample_count": 4}, b"new adapter")
            self.assertEqual(learner._read_checkpoint(domain, tensors=True), (metadata, b"existing adapter"))
            self.assertFalse(list((root / "adapters").glob("*.tmp")))

    @unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "reason model dependencies absent")
    def test_real_lora_training_persists_a_domain_and_can_reload_for_generation(self):
        import torch
        from safetensors.torch import load
        from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen2Tokenizer
        from zipfile import ZipFile

        with TemporaryDirectory() as temp:
            root = Path(temp)
            base = root / "base"
            torch.manual_seed(20)
            vocabulary = {"[UNK]": 0, "[PAD]": 1, "[EOS]": 2, "a": 3, "b": 4}
            tokenizer = Qwen2Tokenizer(
                vocab=vocabulary,
                merges=[],
                unk_token="[UNK]",
                pad_token="[PAD]",
                eos_token="[EOS]",
                chat_template=(
                    "{% for message in messages %}{{ message['content'] + ' ' }}{% endfor %}"
                    "{% if add_generation_prompt %}a{% endif %}"
                ),
            )
            tokenizer.save_pretrained(base)
            model = Qwen2ForCausalLM(Qwen2Config(
                vocab_size=len(vocabulary),
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=2,
                max_position_embeddings=512,
                pad_token_id=1,
                eos_token_id=2,
                bos_token_id=3,
            ))
            model.generation_config.max_new_tokens = 4
            model.generation_config.suppress_tokens = [0, 1, 2]
            model.save_pretrained(base, safe_serialization=True)
            learner = ReasonLearner(root / "adapters", base, device="cpu")
            samples = [{**example, "reason": "abab"} for example in EXAMPLES]
            result = learner.train("采购", samples)
            self.assertEqual(result["sample_count"], 3)
            self.assertGreater(result["optimizer_steps"], 0)
            checkpoint, = list((root / "adapters").glob("*.zip"))
            with ZipFile(checkpoint) as adapter:
                updated = load(adapter.read("adapter.safetensors"))
            self.assertTrue(any(torch.count_nonzero(tensor).item() for name, tensor in updated.items()
                                if name.endswith(".up.weight")))

            reloaded = ReasonLearner(root / "adapters", base, device="cpu")
            self.assertTrue(reloaded.status("采购")["ready"])
            self.assertFalse(reloaded.status("销售")["ready"])
            self.assertTrue(reloaded.generate("采购", samples[0]).strip())
            with self.assertRaises(ReasonLearningError) as other_domain:
                reloaded.generate("销售", samples[0])
            self.assertEqual(other_domain.exception.code, "not_trained")
            reloaded.reset("采购")
            self.assertFalse(reloaded.status("采购")["ready"])
            self.assertTrue((base / "config.json").exists())


if __name__ == "__main__":
    unittest.main()
