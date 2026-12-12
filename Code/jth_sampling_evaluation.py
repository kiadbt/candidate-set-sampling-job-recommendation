#!/usr/bin/env python3
"""Candidate-set validity experiment for the JTH candidate-to-job task.

The official JTH evaluator keys predictions by (candidate_id, timestamp).  The
released test split contains repeated keys, so this implementation groups all
jobs observed for the same candidate and day into one multi-relevance query.
This prevents silent overwriting and makes MAP/recall well-defined.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


SAFE_COMMON_FIELDS = [
    "skills", "expertise_area", "job_category", "contract_type", "zipcode",
    "llm_seniority_level", "llm_hard_skills", "llm_soft_skills",
    "llm_programming_languages", "llm_tools_technologies", "llm_certifications",
]
KS = (1, 5, 10, 20)
SIZES = (100, 500, 1000, 2500, 5000)
RRF_MODEL = "rrf_bm25_minilm"
MINILM_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MINILM_EXPECTED_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
SEMANTIC_BATCH_SIZE = 64
SEMANTIC_MAX_SEQUENCE_LENGTH = 256
SEMANTIC_NORMALIZE = True
MINILM_EMBEDDING_DIMENSION = 384


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("Dataset/external/JTH/data"))
    p.add_argument("--out", type=Path, default=Path("Results/JTH_EvaluationValidity"))
    p.add_argument("--models", nargs="+", default=["random", "popularity", "tfidf"])
    p.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    p.add_argument("--sizes", nargs="+", type=int, default=list(SIZES))
    p.add_argument("--max-queries", type=int, default=None,
                   help="Chronological prefix for a smoke test; omit for full test.")
    p.add_argument("--semantic-model", default=MINILM_MODEL)
    p.add_argument(
        "--semantic-revision", default=None,
        help=(
            "Optional model revision. The default MiniLM model resolves fail-closed to "
            f"{MINILM_EXPECTED_REVISION}."
        ),
    )
    p.add_argument("--semantic-cache", type=Path, default=Path("Results/JTH_Semantic_Cache"))
    p.add_argument("--rrf-constant", type=float, default=60.0)
    return p.parse_args()


def join_fields(df: pd.DataFrame, fields: list[str]) -> pd.Series:
    present = [f for f in fields if f in df.columns]
    cleaned = [df[f].fillna("").astype(str).str.replace(";", " ", regex=False)
               for f in present]
    if not cleaned:
        return pd.Series([""] * len(df), index=df.index)
    out = cleaned[0]
    for col in cleaned[1:]:
        out = out + " " + col
    return out.str.lower().str.replace(r"\s+", " ", regex=True).str.strip()


def query_seed(seed: int, candidate_id: int, timestamp: pd.Timestamp, strategy: str) -> int:
    raw = f"{seed}|{candidate_id}|{timestamp.date()}|{strategy}".encode()
    return int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), "little")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def semantic_cache_config(model_name: str, revision: str | None) -> dict[str, object]:
    if model_name == MINILM_MODEL:
        if revision is None:
            revision = MINILM_EXPECTED_REVISION
        elif revision != MINILM_EXPECTED_REVISION:
            raise RuntimeError(
                f"{MINILM_MODEL} must use pinned revision {MINILM_EXPECTED_REVISION}; "
                f"received {revision!r}"
            )
    return {
        "model": model_name,
        "revision": revision,
        "batch_size": SEMANTIC_BATCH_SIZE,
        "max_sequence_length": SEMANTIC_MAX_SEQUENCE_LENGTH,
        "normalize_embeddings": SEMANTIC_NORMALIZE,
        "pooling": "model-defined mean token pooling",
        "similarity": "cosine-equivalent inner product",
        "dtype": "float32",
        "expected_dimension": (
            MINILM_EMBEDDING_DIMENSION if model_name == MINILM_MODEL else None
        ),
    }


def text_digest(texts: pd.Series, model_name: str,
                revision: str | None = None) -> str:
    config = semantic_cache_config(model_name, revision)
    h = hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8"))
    for value in texts:
        h.update(str(value).encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()


def semantic_embeddings(texts: pd.Series, model_name: str, cache_dir: Path,
                        label: str,
                        revision: str | None = None,
                        ) -> tuple[np.ndarray, str, bool]:
    config = semantic_cache_config(model_name, revision)
    resolved_revision = config["revision"]
    digest = text_digest(texts, model_name, resolved_revision)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{label}_{digest[:16]}.npy"
    meta_path = path.with_suffix(".json")
    if path.exists():
        if not meta_path.exists():
            raise ValueError(f"Semantic cache lacks fail-closed metadata: {meta_path}")
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        expected_metadata = {
            "cache_schema": 3,
            "label": label,
            "ordered_text_and_config_sha256": digest,
            **config,
        }
        if (
            set(metadata) != set(expected_metadata) | {"array_sha256"}
            or any(metadata.get(key) != value for key, value in expected_metadata.items())
        ):
            raise ValueError(f"Semantic cache metadata mismatch: {meta_path}")
        if metadata["array_sha256"] != file_sha256(path):
            raise ValueError(f"Semantic cache array hash mismatch: {path}")
        arr = np.load(path, allow_pickle=False)
        validate_semantic_array(arr, len(texts), config, path)
        return arr, digest, True
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(
        model_name, revision=resolved_revision, local_files_only=True, device="cpu"
    )
    model.max_seq_length = SEMANTIC_MAX_SEQUENCE_LENGTH
    arr = model.encode(
        texts.tolist(), batch_size=SEMANTIC_BATCH_SIZE, show_progress_bar=True,
        convert_to_numpy=True, normalize_embeddings=SEMANTIC_NORMALIZE,
    )
    arr = np.asarray(arr, dtype=np.float32)
    validate_semantic_array(arr, len(texts), config, path)
    temporary = path.with_suffix(".tmp.npy")
    np.save(temporary, arr)
    temporary.replace(path)
    metadata = {
        "cache_schema": 3,
        "label": label,
        "ordered_text_and_config_sha256": digest,
        **config,
        "array_sha256": file_sha256(path),
    }
    temporary_meta = meta_path.with_suffix(".tmp.json")
    temporary_meta.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    temporary_meta.replace(meta_path)
    return arr, digest, False


def validate_semantic_array(
    array: np.ndarray,
    expected_rows: int,
    config: dict[str, object],
    path: Path,
) -> None:
    """Fail closed on semantic-cache shape, dtype, and finite values."""
    expected_dimension = config["expected_dimension"]
    invalid = (
        array.ndim != 2
        or array.shape[0] != expected_rows
        or array.dtype != np.dtype(str(config["dtype"]))
        or (expected_dimension is not None and array.shape[1] != expected_dimension)
        or not np.isfinite(array).all()
    )
    if invalid:
        raise ValueError(f"Invalid semantic embedding cache: {path}")


def metric_row(ranked: np.ndarray, relevant: set[int], k: int) -> dict[str, float]:
    top = ranked[:k]
    hits = np.fromiter((int(x) in relevant for x in top), dtype=np.int8)
    nh = int(hits.sum())
    precision = nh / k
    recall = nh / len(relevant)
    hit = float(nh > 0)
    dcg = float(sum(v / math.log2(i + 2) for i, v in enumerate(hits)))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    ndcg = dcg / ideal if ideal else 0.0
    ap_sum = 0.0
    seen = 0
    for i, v in enumerate(hits, 1):
        if v:
            seen += 1
            ap_sum += seen / i
    ap = ap_sum / min(len(relevant), k)
    rr = 1.0 / (int(np.flatnonzero(hits)[0]) + 1) if nh else 0.0
    return {"precision": precision, "recall": recall, "hitrate": hit,
            "ndcg": ndcg, "map": ap, "mrr": rr}


def reciprocal_rank_fusion_within_candidates(
    job_ids: np.ndarray,
    candidate_indices: np.ndarray,
    lexical_scores: np.ndarray,
    semantic_scores: np.ndarray,
    output_depth: int,
    constant: float = 60.0,
) -> np.ndarray:
    """Exact deterministic RRF with ranks formed inside one candidate set."""
    if constant <= 0:
        raise ValueError("RRF constant must be positive")
    identifiers = job_ids[candidate_indices]
    lexical_order = np.lexsort(
        (identifiers, -lexical_scores[candidate_indices])
    )
    semantic_order = np.lexsort(
        (identifiers, -semantic_scores[candidate_indices])
    )
    lexical_ranks = np.empty(len(candidate_indices), dtype=np.int64)
    semantic_ranks = np.empty(len(candidate_indices), dtype=np.int64)
    lexical_ranks[lexical_order] = np.arange(1, len(candidate_indices) + 1, dtype=np.int64)
    semantic_ranks[semantic_order] = np.arange(1, len(candidate_indices) + 1, dtype=np.int64)
    fused_scores = (
        1.0 / (constant + lexical_ranks)
        + 1.0 / (constant + semantic_ranks)
    )
    fused_order = np.lexsort((identifiers, -fused_scores))
    return identifiers[fused_order[: min(int(output_depth), len(fused_order))]]


def sampled_negative_order(eligible: np.ndarray, relevant_idx: np.ndarray,
                           strategy: str, rng: np.random.Generator,
                           pop_weights: np.ndarray) -> np.ndarray:
    """Draw one order so candidate sets are nested within query/seed/strategy."""
    relset = set(relevant_idx.tolist())
    negatives = np.fromiter((x for x in eligible if int(x) not in relset), dtype=np.int32)
    if strategy == "uniform":
        return rng.permutation(negatives)
    # Plackett-Luce weighted ordering via exponential races. This is an exact
    # weighted-without-replacement ordering and avoids five independent draws.
    weights = pop_weights[negatives].astype(np.float64)
    keys = -np.log(np.maximum(rng.random(len(negatives)), np.finfo(float).tiny)) / weights
    return negatives[np.argsort(keys, kind="stable")]


def main() -> None:
    args = parse_args()
    allowed_models = {
        "random", "popularity", "tfidf", "bm25", "semantic",
        "recency_pop", "item_knn", RRF_MODEL,
    }
    unknown_models = set(args.models) - allowed_models
    if unknown_models:
        raise ValueError(f"Unknown models: {sorted(unknown_models)}")
    if len(args.models) != len(set(args.models)):
        raise ValueError("Duplicate model names are not allowed")
    if RRF_MODEL in args.models:
        if not math.isclose(args.rrf_constant, 60.0):
            raise RuntimeError("Fixed RRF sensitivity requires constant=60")
        protected_outputs = ("per_query_metrics.csv.gz", "summary_metrics.csv", "audit.json")
        existing = [name for name in protected_outputs if (args.out / name).exists()]
        if existing:
            raise RuntimeError(
                f"RRF revision output directory is not fresh; existing files: {existing}"
            )
    started = time.time()
    args.out.mkdir(parents=True, exist_ok=True)

    jobs = pd.read_csv(args.data / "jobs.csv")
    candidates = pd.read_csv(args.data / "candidates.csv")
    train = pd.read_csv(args.data / "binary" / "train.csv")
    test_raw = pd.read_csv(args.data / "binary" / "test.csv")
    jobs["create_date"] = pd.to_datetime(jobs["create_date"])
    candidates["create_date"] = pd.to_datetime(candidates["create_date"])
    train["timestamp"] = pd.to_datetime(train["timestamp"])
    test_raw["timestamp"] = pd.to_datetime(test_raw["timestamp"])

    audit = {
        "raw_test_rows": int(len(test_raw)),
        "duplicate_exact_test_rows": int(test_raw.duplicated().sum()),
        "duplicate_candidate_date_rows": int(test_raw.duplicated(["candidate_id", "timestamp"]).sum()),
        "provenance": {
            "evaluator_file": Path(__file__).name,
            "evaluator_sha256": file_sha256(Path(__file__)),
            "inputs": [
                {
                    "dataset_relative_path": path.relative_to(args.data).as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": file_sha256(path),
                }
                for path in (
                    args.data / "jobs.csv",
                    args.data / "candidates.csv",
                    args.data / "binary" / "train.csv",
                    args.data / "binary" / "test.csv",
                )
            ],
        },
    }
    # Exact duplicated records provide no additional relevance information.
    test = test_raw.drop_duplicates().copy()
    grouped = (test.groupby(["candidate_id", "timestamp"], sort=True)["job_id"]
               .agg(lambda x: sorted(set(map(int, x)))).reset_index(name="relevant_jobs"))
    audit["all_unique_candidate_date_queries"] = int(len(grouped))
    audit["all_multi_relevance_queries"] = int((grouped.relevant_jobs.str.len() > 1).sum())
    if args.max_queries:
        grouped = grouped.head(args.max_queries).copy()
    audit["evaluated_candidate_date_queries"] = int(len(grouped))
    audit["unique_test_events_after_exact_deduplication"] = int(len(test))
    audit["multi_relevance_queries"] = int((grouped.relevant_jobs.str.len() > 1).sum())

    jobs = jobs.sort_values("job_id").reset_index(drop=True)
    candidates = candidates.set_index("candidate_id", drop=False)
    job_ids = jobs.job_id.to_numpy(dtype=np.int64)
    jid_to_idx = {int(j): i for i, j in enumerate(job_ids)}
    job_dates = jobs.create_date.to_numpy(dtype="datetime64[ns]")
    train_candidates = set(map(int, train.candidate_id.unique()))
    pop = train.job_id.value_counts().to_dict()
    pop_scores = np.array([pop.get(int(j), 0) for j in job_ids], dtype=np.float64)
    # Add-one smoothing gives every eligible job non-zero sampling probability.
    pop_weights = pop_scores + 1.0

    unknown_targets = sorted({j for xs in grouped.relevant_jobs for j in xs if j not in jid_to_idx})
    if unknown_targets:
        raise ValueError(f"Test targets absent from jobs.csv: {unknown_targets[:10]}")
    target_after_query = 0
    for row in grouped.itertuples(index=False):
        target_after_query += sum(job_dates[jid_to_idx[j]] > np.datetime64(row.timestamp)
                                  for j in row.relevant_jobs)
    if target_after_query:
        raise ValueError(f"{target_after_query} targets were created after their query date")

    candidate_rows = candidates.loc[grouped.candidate_id.unique()]
    candidate_vector_row = {int(cid): i for i, cid in enumerate(candidate_rows.index)}
    job_text = join_fields(jobs, SAFE_COMMON_FIELDS)
    candidate_text = join_fields(candidate_rows, SAFE_COMMON_FIELDS)

    tfidf_jobs = tfidf_candidates = None
    if "tfidf" in args.models:
        vectorizer = TfidfVectorizer(min_df=2, max_df=0.98, sublinear_tf=True,
                                     ngram_range=(1, 2), max_features=100_000,
                                     norm="l2", dtype=np.float32)
        tfidf_jobs = vectorizer.fit_transform(job_text)
        tfidf_candidates = vectorizer.transform(candidate_text)
        tfidf_candidates = sparse.csr_matrix(tfidf_candidates)
        audit["tfidf_vocabulary_size"] = int(len(vectorizer.vocabulary_))

    bm25_jobs = bm25_candidates = None
    if "bm25" in args.models or RRF_MODEL in args.models:
        cv = CountVectorizer(min_df=2, max_df=0.98, ngram_range=(1, 2),
                             max_features=100_000, dtype=np.float32)
        counts = sparse.csr_matrix(cv.fit_transform(job_text), dtype=np.float32)
        qcounts = sparse.csr_matrix(cv.transform(candidate_text), dtype=np.float32)
        qcounts.data[:] = 1.0
        n_docs = counts.shape[0]
        df = np.asarray((counts > 0).sum(axis=0)).ravel()
        idf = np.log1p((n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
        lengths = np.asarray(counts.sum(axis=1)).ravel()
        avgdl = float(lengths.mean())
        k1, b = 1.5, 0.75
        rows_idx = np.repeat(np.arange(counts.shape[0]), np.diff(counts.indptr))
        denom = counts.data + k1 * (1 - b + b * lengths[rows_idx] / avgdl)
        counts.data = counts.data * (k1 + 1) / denom
        bm25_jobs = counts.multiply(idf).tocsr()
        bm25_candidates = qcounts
        audit["bm25_vocabulary_size"] = int(len(cv.vocabulary_))
        audit["bm25_parameters"] = {"k1": k1, "b": b}

    semantic_jobs = semantic_candidates = None
    if "semantic" in args.models or RRF_MODEL in args.models:
        semantic_jobs, job_digest, job_cache_hit = semantic_embeddings(
            job_text, args.semantic_model, args.semantic_cache, "jobs",
            args.semantic_revision)
        semantic_candidates, candidate_digest, candidate_cache_hit = semantic_embeddings(
            candidate_text, args.semantic_model, args.semantic_cache, "candidates",
            args.semantic_revision)
        if semantic_jobs.shape[1] != semantic_candidates.shape[1]:
            raise ValueError("Job and candidate semantic dimensions differ")
        semantic_config = semantic_cache_config(
            args.semantic_model, args.semantic_revision
        )
        audit["semantic"] = {
            "model": args.semantic_model,
            "revision": semantic_config["revision"],
            "dimension": int(semantic_jobs.shape[1]),
            "normalized": True,
            "batch_size": SEMANTIC_BATCH_SIZE,
            "max_sequence_length": SEMANTIC_MAX_SEQUENCE_LENGTH,
            "pooling": "model-defined mean token pooling",
            "similarity": "cosine-equivalent inner product",
            "device": "cpu",
            "job_text_sha256": job_digest,
            "candidate_text_sha256": candidate_digest,
            "job_cache_hit": job_cache_hit,
            "candidate_cache_hit": candidate_cache_hit,
        }

    cf_seen = cf_item_similarity = cf_candidate_row = None
    if "item_knn" in args.models:
        train_unique = train[["candidate_id", "job_id"]].drop_duplicates()
        cf_candidates = np.sort(train_unique.candidate_id.unique())
        cf_candidate_row = {int(cid): i for i, cid in enumerate(cf_candidates)}
        rr = train_unique.candidate_id.map(cf_candidate_row).to_numpy()
        cc = train_unique.job_id.map(jid_to_idx).to_numpy()
        valid = ~pd.isna(cc)
        interaction = sparse.csr_matrix(
            (np.ones(int(valid.sum()), dtype=np.float32),
             (rr[valid], cc[valid].astype(np.int32))),
            shape=(len(cf_candidates), len(job_ids)))
        col_norm = np.sqrt(np.asarray(interaction.sum(axis=0)).ravel())
        inv_norm = np.divide(1.0, col_norm, out=np.zeros_like(col_norm), where=col_norm > 0)
        normalized = interaction.multiply(inv_norm).tocsr()
        cf_seen = interaction
        cf_item_similarity = (normalized.T @ normalized).tocsr()
        audit["item_knn_train_candidates"] = int(len(cf_candidates))
        audit["item_knn_unique_interactions"] = int(interaction.nnz)
        audit["item_knn_similarity_nonzeros"] = int(cf_item_similarity.nnz)

    rows: list[dict] = []
    for qi, q in enumerate(grouped.itertuples(index=False)):
        cid, ts, relevant_jobs = int(q.candidate_id), q.timestamp, set(q.relevant_jobs)
        eligible = np.flatnonzero(job_dates <= np.datetime64(ts)).astype(np.int32)
        relevant_idx = np.array([jid_to_idx[j] for j in relevant_jobs], dtype=np.int32)
        group = "warm" if cid in train_candidates else "cold"
        score_by_model: dict[str, np.ndarray | tuple[np.ndarray, np.ndarray]] = {}
        if "random" in args.models:
            score_by_model["random"] = np.random.default_rng(
                query_seed(0, cid, ts, "model_random")).random(len(job_ids))
        if "popularity" in args.models:
            score_by_model["popularity"] = pop_scores
        if "tfidf" in args.models:
            score_by_model["tfidf"] = (tfidf_jobs @ tfidf_candidates[candidate_vector_row[cid]].T).toarray().ravel()
        bm25_query_scores = None
        semantic_query_scores = None
        if "bm25" in args.models or RRF_MODEL in args.models:
            bm25_query_scores = (
                bm25_jobs @ bm25_candidates[candidate_vector_row[cid]].T
            ).toarray().ravel()
            if "bm25" in args.models:
                score_by_model["bm25"] = bm25_query_scores
        if "semantic" in args.models or RRF_MODEL in args.models:
            semantic_query_scores = semantic_jobs @ semantic_candidates[candidate_vector_row[cid]]
            if "semantic" in args.models:
                score_by_model["semantic"] = semantic_query_scores
        if RRF_MODEL in args.models:
            if bm25_query_scores is None or semantic_query_scores is None:
                raise AssertionError("RRF components were not prepared")
            score_by_model[RRF_MODEL] = (bm25_query_scores, semantic_query_scores)
        if "recency_pop" in args.models:
            age_days = np.maximum(0.0, (np.datetime64(ts) - job_dates) / np.timedelta64(1, "D"))
            score_by_model["recency_pop"] = pop_scores * np.exp(-0.02 * age_days)
        if "item_knn" in args.models:
            row = cf_candidate_row.get(cid)
            if row is None:
                score_by_model["item_knn"] = np.zeros(len(job_ids), dtype=np.float32)
            else:
                seen_idx = cf_seen[row].indices
                score_by_model["item_knn"] = np.asarray(
                    cf_item_similarity[:, seen_idx].sum(axis=1)).ravel()

        for model, scores in score_by_model.items():
            # Stable job-id tie break via stable sort over job-id-ordered rows.
            if model == RRF_MODEL:
                lexical_scores, semantic_scores = scores
                full_ranked_ids = reciprocal_rank_fusion_within_candidates(
                    job_ids, eligible, lexical_scores, semantic_scores, max(KS),
                    constant=args.rrf_constant,
                )
            else:
                full_order = eligible[np.lexsort((job_ids[eligible], -scores[eligible]))]
                full_ranked_ids = job_ids[full_order]
            for k in KS:
                vals = metric_row(full_ranked_ids, relevant_jobs, k)
                rows.append({"query_index": qi, "candidate_id": cid, "timestamp": ts.date().isoformat(),
                             "group": group, "n_relevant": len(relevant_jobs),
                             "eligible_catalog": len(eligible), "model": model,
                             "strategy": "full", "seed": 0, "candidate_size": -1,
                             "k": k, **vals})
            for strategy in ("uniform", "popularity_weighted"):
                for seed in args.seeds:
                    rng = np.random.default_rng(query_seed(seed, cid, ts, strategy))
                    negative_order = sampled_negative_order(
                        eligible, relevant_idx, strategy, rng, pop_weights)
                    for size in sorted(set(args.sizes)):
                        n_take = min(len(negative_order), max(0, size - len(relevant_idx)))
                        chosen = (eligible if size >= len(eligible) else
                                  np.concatenate([relevant_idx, negative_order[:n_take]]))
                        if model == RRF_MODEL:
                            lexical_scores, semantic_scores = scores
                            ranked_ids = reciprocal_rank_fusion_within_candidates(
                                job_ids, chosen, lexical_scores, semantic_scores, max(KS),
                                constant=args.rrf_constant,
                            )
                        else:
                            order = chosen[np.lexsort((job_ids[chosen], -scores[chosen]))]
                            ranked_ids = job_ids[order]
                        for k in KS:
                            vals = metric_row(ranked_ids, relevant_jobs, k)
                            rows.append({"query_index": qi, "candidate_id": cid, "timestamp": ts.date().isoformat(),
                                         "group": group, "n_relevant": len(relevant_jobs),
                                         "eligible_catalog": len(eligible), "model": model,
                                         "strategy": strategy, "seed": seed,
                                         "candidate_size": min(size, len(eligible)), "k": k, **vals})
        if (qi + 1) % 250 == 0:
            print(f"Processed {qi + 1}/{len(grouped)} queries", flush=True)

    per_query = pd.DataFrame(rows)
    with gzip.open(args.out / "per_query_metrics.csv.gz", "wt", encoding="utf-8", newline="") as fh:
        per_query.to_csv(fh, index=False)
    metric_cols = ["precision", "recall", "hitrate", "ndcg", "map", "mrr"]
    summary_source = pd.concat(
        [per_query, per_query.assign(group="all")], ignore_index=True)
    summary = (summary_source.groupby(["group", "model", "strategy", "seed", "candidate_size", "k"],
                                 as_index=False)[metric_cols].mean())
    summary.to_csv(args.out / "summary_metrics.csv", index=False)
    audit.update({
        "models": list(args.models), "seeds": list(args.seeds), "candidate_sizes": list(args.sizes),
        "metrics_at": list(KS), "safe_profile_fields": SAFE_COMMON_FIELDS,
        "sensitive_fields_excluded": ["llm_sex", "llm_nationality", "llm_age_bucket"],
        "elapsed_seconds": round(time.time() - started, 3),
        "output_rows": int(len(per_query)),
        "rrf": {
            "included": RRF_MODEL in args.models,
            "status": "fixed post-decision sensitivity",
            "components": ["bm25", "semantic"],
            "retrieval_depth": "complete declared candidate set",
            "constant": args.rrf_constant,
            "component_ranks_recomputed_within_each_candidate_set": True,
            "tie_break": "ascending job_id",
        },
    })
    (args.out / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
