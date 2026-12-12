from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import jth_sampling_evaluation as base
import revision_r1_jth_temporal_contamination as temporal


class FakeSentenceTransformer:
    calls: list[dict[str, object]] = []

    def __init__(self, model_name: str, **kwargs: object) -> None:
        self.model_name = model_name
        self.kwargs = kwargs
        self.max_seq_length = None
        self.__class__.calls.append({"model_name": model_name, **kwargs})

    def encode(self, texts: list[str], **kwargs: object) -> np.ndarray:
        self.__class__.calls.append({"encode": kwargs, "max_seq_length": self.max_seq_length})
        array = np.ones(
            (len(texts), base.MINILM_EMBEDDING_DIMENSION), dtype=np.float32
        )
        return array / np.linalg.norm(array, axis=1, keepdims=True)


class JthSemanticProvenanceTests(unittest.TestCase):
    def setUp(self) -> None:
        FakeSentenceTransformer.calls.clear()

    def test_default_minilm_rejects_wrong_revision(self) -> None:
        self.assertEqual(
            base.semantic_cache_config(base.MINILM_MODEL, None)["revision"],
            base.MINILM_EXPECTED_REVISION,
        )
        self.assertEqual(
            temporal.semantic_cache_config(temporal.SEMANTIC_MODEL, None)["revision"],
            temporal.SEMANTIC_REVISION,
        )
        with self.assertRaises(RuntimeError):
            base.semantic_cache_config(base.MINILM_MODEL, "main")
        with self.assertRaises(RuntimeError):
            temporal.semantic_cache_config(temporal.SEMANTIC_MODEL, "main")

    def test_digest_includes_revision_and_encoding_configuration(self) -> None:
        texts = pd.Series(["alpha", "beta"])
        pinned = base.text_digest(texts, base.MINILM_MODEL, base.MINILM_EXPECTED_REVISION)
        custom_a = base.text_digest(texts, "local/custom", "rev-a")
        custom_b = base.text_digest(texts, "local/custom", "rev-b")
        self.assertNotEqual(pinned, custom_a)
        self.assertNotEqual(custom_a, custom_b)

    def test_cache_requires_exact_metadata_and_reuses_verified_array(self) -> None:
        fake_module = types.SimpleNamespace(SentenceTransformer=FakeSentenceTransformer)
        texts = pd.Series(["alpha", "beta"])
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary)
            with mock.patch.dict(sys.modules, {"sentence_transformers": fake_module}):
                first, digest, first_hit = base.semantic_embeddings(
                    texts, base.MINILM_MODEL, cache, "jobs",
                    base.MINILM_EXPECTED_REVISION,
                )
                second, second_digest, second_hit = base.semantic_embeddings(
                    texts, base.MINILM_MODEL, cache, "jobs",
                    base.MINILM_EXPECTED_REVISION,
                )
            self.assertFalse(first_hit)
            self.assertTrue(second_hit)
            self.assertEqual(digest, second_digest)
            np.testing.assert_array_equal(first, second)
            self.assertEqual(FakeSentenceTransformer.calls[0]["revision"],
                             base.MINILM_EXPECTED_REVISION)
            metadata_path = next(cache.glob("jobs_*.json"))
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            array_path = next(cache.glob("jobs_*.npy"))
            self.assertEqual(metadata["cache_schema"], 3)
            self.assertEqual(metadata["revision"], base.MINILM_EXPECTED_REVISION)
            self.assertEqual(metadata["max_sequence_length"], 256)
            self.assertEqual(metadata["expected_dimension"], 384)
            self.assertEqual(metadata["dtype"], "float32")
            self.assertEqual(metadata["array_sha256"], base.file_sha256(array_path))
            self.assertTrue(metadata["normalize_embeddings"])

            metadata["revision"] = "tampered"
            metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaises(ValueError):
                base.semantic_embeddings(
                    texts, base.MINILM_MODEL, cache, "jobs",
                    base.MINILM_EXPECTED_REVISION,
                )

    def test_cache_rejects_array_hash_mismatch(self) -> None:
        fake_module = types.SimpleNamespace(SentenceTransformer=FakeSentenceTransformer)
        texts = pd.Series(["alpha", "beta"])
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary)
            with mock.patch.dict(sys.modules, {"sentence_transformers": fake_module}):
                base.semantic_embeddings(
                    texts, base.MINILM_MODEL, cache, "jobs",
                    base.MINILM_EXPECTED_REVISION,
                )
            array_path = next(cache.glob("jobs_*.npy"))
            array_path.write_bytes(b"tampered-cache")
            with self.assertRaisesRegex(ValueError, "array hash mismatch"):
                base.semantic_embeddings(
                    texts, base.MINILM_MODEL, cache, "jobs",
                    base.MINILM_EXPECTED_REVISION,
                )

    def test_cache_rejects_wrong_dimension_and_dtype_even_with_matching_hash(self) -> None:
        fake_module = types.SimpleNamespace(SentenceTransformer=FakeSentenceTransformer)
        texts = pd.Series(["alpha", "beta"])
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary)
            with mock.patch.dict(sys.modules, {"sentence_transformers": fake_module}):
                base.semantic_embeddings(
                    texts, base.MINILM_MODEL, cache, "jobs",
                    base.MINILM_EXPECTED_REVISION,
                )
            array_path = next(cache.glob("jobs_*.npy"))
            metadata_path = next(cache.glob("jobs_*.json"))
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

            np.save(array_path, np.ones((len(texts), 383), dtype=np.float32))
            metadata["array_sha256"] = base.file_sha256(array_path)
            metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid semantic embedding cache"):
                base.semantic_embeddings(
                    texts, base.MINILM_MODEL, cache, "jobs",
                    base.MINILM_EXPECTED_REVISION,
                )

            np.save(array_path, np.ones((len(texts), 384), dtype=np.float64))
            metadata["array_sha256"] = base.file_sha256(array_path)
            metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid semantic embedding cache"):
                base.semantic_embeddings(
                    texts, base.MINILM_MODEL, cache, "jobs",
                    base.MINILM_EXPECTED_REVISION,
                )

    def test_temporal_loader_passes_exact_revision_and_records_metadata(self) -> None:
        fake_module = types.SimpleNamespace(SentenceTransformer=FakeSentenceTransformer)
        texts = pd.Series(["alpha", "beta"])
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary)
            with mock.patch.dict(sys.modules, {"sentence_transformers": fake_module}):
                array, digest, cache_hit, cache_path = temporal.semantic_embeddings(
                    texts, temporal.SEMANTIC_MODEL, cache, "jobs",
                    temporal.SEMANTIC_REVISION,
                )
            self.assertFalse(cache_hit)
            self.assertEqual(array.shape, (2, 384))
            self.assertIn(digest[:16], cache_path.name)
            self.assertEqual(FakeSentenceTransformer.calls[0]["revision"],
                             temporal.SEMANTIC_REVISION)
            metadata = json.loads(cache_path.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["cache_schema"], 3)
            self.assertEqual(metadata["revision"], temporal.SEMANTIC_REVISION)
            self.assertEqual(metadata["batch_size"], 64)
            self.assertEqual(metadata["max_sequence_length"], 256)
            self.assertEqual(metadata["expected_dimension"], 384)
            self.assertEqual(metadata["dtype"], "float32")
            self.assertEqual(metadata["array_sha256"], temporal.sha256(cache_path))

            cache_path.write_bytes(b"tampered-cache")
            with self.assertRaisesRegex(ValueError, "array hash mismatch"):
                temporal.semantic_embeddings(
                    texts, temporal.SEMANTIC_MODEL, cache, "jobs",
                    temporal.SEMANTIC_REVISION,
                )


if __name__ == "__main__":
    unittest.main()
