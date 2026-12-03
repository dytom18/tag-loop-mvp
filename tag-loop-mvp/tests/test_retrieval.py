from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.retrieval import (
    RAGKnowledgeService,
    lexical_tokens,
    split_knowledge_text,
)


def fake_encoder(texts: list[str]) -> np.ndarray:
    vectors = []
    for text in texts:
        if "人事" in text or "员工" in text or "薪资" in text:
            vectors.append([1.0, 0.0, 0.0, 0.0])
        elif "合同" in text or "付款" in text:
            vectors.append([0.0, 1.0, 0.0, 0.0])
        elif "身份证" in text or "凭据" in text:
            vectors.append([0.0, 0.0, 1.0, 0.0])
        else:
            vectors.append([0.0, 0.0, 0.0, 1.0])
    return np.asarray(vectors, dtype="float32")


class RetrievalTests(unittest.TestCase):
    def test_chunking_respects_size(self):
        chunks = split_knowledge_text("公开数据分类要求。" * 300, max_chars=300)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(item) <= 300 for item in chunks))
        self.assertIn("员工", lexical_tokens("员工薪资"))
        self.assertIn("工薪", lexical_tokens("员工薪资"))
        self.assertIn("薪资", lexical_tokens("员工薪资"))
        self.assertIn("身份证", lexical_tokens("身份证号码"))
        self.assertIn("api_private_key", lexical_tokens("api_private_key 字段"))

    def test_documents_and_cases_are_filtered_by_knowledge_base(self):
        with tempfile.TemporaryDirectory() as temp:
            service = RAGKnowledgeService(
                Path(temp) / "rag.sqlite3",
                fake_encoder,
            )
            service.add_document(
                title="人事分类标准",
                content="员工薪资和绩效属于敏感数据，仅限人力资源查看。",
                knowledge_base="人事知识库",
                suggested_label="L3 敏感",
            )
            service.add_document(
                title="合同分类标准",
                content="合同付款节点和验收标准属于内部业务数据。",
                knowledge_base="合同知识库",
                suggested_label="L2 内部",
            )
            service.index_case(
                record_id=10,
                text="员工工资和绩效表仅限人力资源访问。",
                human_label="L3 敏感",
                knowledge_base="人事知识库",
            )

            results = service.search(
                "员工薪资如何分级",
                "人事知识库",
                limit=5,
            )
            self.assertTrue(results)
            self.assertEqual(service.status()["knowledge_bases"], {"人事知识库": 1, "合同知识库": 1})
            self.assertTrue(
                all(item["knowledge_base"] == "人事知识库" for item in results)
            )
            self.assertIn("case", {item["kind"] for item in results})
            self.assertIn("policy", {item["kind"] for item in results})
            self.assertTrue(any("bm25_score" in item for item in results))
            self.assertTrue(
                all(item["rerank"] == "RRF(dense, bm25)" for item in results)
            )

            contract = service.search(
                "员工合同付款节点",
                "合同知识库",
                limit=5,
            )
            self.assertTrue(contract)
            self.assertTrue(
                all(item["knowledge_base"] == "合同知识库" for item in contract)
            )

    def test_document_delete_clears_remote_indexes(self):
        class RecordingBackend:
            def __init__(self):
                self.deleted = []

            def delete_reference(self, reference_type, reference_id):
                self.deleted.append((reference_type, reference_id))

        with tempfile.TemporaryDirectory() as temp:
            service = RAGKnowledgeService(
                Path(temp) / "rag.sqlite3",
                fake_encoder,
            )
            document = service.add_document(
                title="待删除制度",
                content="员工手机号属于敏感数据。",
                knowledge_base="人事知识库",
            )
            dense = RecordingBackend()
            bm25 = RecordingBackend()
            service.dense_backend = dense
            service.bm25_backend = bm25

            service.delete_document(document["document_id"])

            expected = ("document", str(document["document_id"]))
            self.assertEqual(dense.deleted, [expected])
            self.assertEqual(bm25.deleted, [expected])
            self.assertFalse(
                service.list_documents(knowledge_base="人事知识库")
            )

    def test_embedding_outage_keeps_scoped_keyword_retrieval(self):
        offline = False

        def toggled_encoder(texts):
            if offline:
                raise ConnectionError("BGE 服务已断开")
            return fake_encoder(texts)

        with tempfile.TemporaryDirectory() as temp:
            service = RAGKnowledgeService(Path(temp) / "rag.sqlite3", toggled_encoder)
            for kb in ("CRM", "其他企业"):
                service.add_document(
                    title="客户分级制度", content="客户手机号仅限售后回访，属于敏感数据。",
                    knowledge_base=kb,
                )
                service.index_case(
                    record_id=1 if kb == "CRM" else 2,
                    text="客户手机号用于售后回访", human_label="L3 敏感",
                    knowledge_base=kb,
                )
            offline = True
            results = service.search("客户手机号售后回访", "CRM")
            self.assertEqual({item["kind"] for item in results}, {"policy", "case"})
            self.assertTrue(all(item["knowledge_base"] == "CRM" for item in results))
            self.assertTrue(all("bm25_score" in item for item in results))
            self.assertTrue(all("vector_rank" not in item for item in results))


if __name__ == "__main__":
    unittest.main()
