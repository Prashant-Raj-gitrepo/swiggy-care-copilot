import json
import re
from pathlib import Path
from functools import lru_cache

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from src.text import load_encoder


ROOT = Path(__file__).resolve().parent.parent
POLICY_PATH = ROOT / "data" / "raw" / "policies.md"
STORE_DIR = ROOT / "data" / "processed" / "rag"
DOCS_DIR = ROOT / "docs"

CHUNK_SIZE = 200


# 1. DOCUMENT CHUNKING

def section_chunker(text):
    pattern = r"^##\s+(P\d{2})\s*-\s*(.+?)\s*$"

    matches = list(
        re.finditer(pattern, text, flags=re.MULTILINE)
    )

    chunks = []

    for i, match in enumerate(matches):
        start = match.end()

        end = (
            matches[i + 1].start()
            if i + 1 < len(matches)
            else len(text)
        )

        policy_id = match.group(1)
        title = match.group(2)
        body = text[start:end].strip()

        chunks.append({
            "id": policy_id,
            "title": title,
            "text": f"{title}\n{body}",
            "policy_ids": [policy_id],
        })

    return chunks


def fixed_size_chunker(text, size=CHUNK_SIZE):
    pattern = r"^##\s+(P\d{2})\s*-"

    matches = list(
        re.finditer(pattern, text, flags=re.MULTILINE)
    )

    spans = []

    for i, match in enumerate(matches):
        end = (
            matches[i + 1].start()
            if i + 1 < len(matches)
            else len(text)
        )

        spans.append(
            (match.start(), end, match.group(1))
        )

    chunks = []

    for start in range(0, len(text), size):
        end = min(start + size, len(text))

        policy_ids = [
            policy_id
            for left, right, policy_id in spans
            if start < right and end > left
        ]

        chunks.append({
            "id": f"F{len(chunks) + 1:03d}",
            "text": text[start:end],
            "policy_ids": policy_ids,
        })

    return chunks


# 2. CUSTOM COSINE SIMILARITY

def cosine_sim(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator == 0:
        return 0.0

    return float(np.dot(a, b) / denominator)


# 3. EMBEDDINGS AND VECTOR STORE

def embed_texts(texts):
    return load_encoder().encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )


def create_store(chunks):
    embeddings = embed_texts(
        [chunk["text"] for chunk in chunks]
    )

    return {
        "chunks": chunks,
        "embeddings": embeddings,
    }


def save_store(store, name):
    STORE_DIR.mkdir(parents=True, exist_ok=True)

    metadata_path = STORE_DIR / f"{name}_chunks.json"
    embeddings_path = STORE_DIR / f"{name}_embeddings.npy"

    metadata_path.write_text(
        json.dumps(store["chunks"], indent=2),
        encoding="utf-8",
    )

    np.save(
        embeddings_path,
        store["embeddings"],
    )


@lru_cache(maxsize=2)
def load_store(name="section"):
    metadata_path = STORE_DIR / f"{name}_chunks.json"
    embeddings_path = STORE_DIR / f"{name}_embeddings.npy"

    return {
        "chunks": json.loads(
            metadata_path.read_text(encoding="utf-8")
        ),
        "embeddings": np.load(
            embeddings_path,
            allow_pickle=False,
        ),
    }


# 4. SEMANTIC RETRIEVAL

def retrieve(query, k=3, store=None):
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty.")

    if k < 1:
        raise ValueError("k must be positive.")

    if store is None:
        store = load_store("section")

    query_vector = embed_texts([query])[0]

    results = []

    for chunk, vector in zip(
        store["chunks"],
        store["embeddings"],
    ):
        score = cosine_sim(query_vector, vector)

        results.append({
            **chunk,
            "score": score,
        })

    results.sort(
        key=lambda item: item["score"],
        reverse=True,
    )

    return results[:k]


# 5. KEYWORD BASELINE

def tokenize(text):
    return set(re.findall(r"\b\w+\b", text.lower()))


def keyword_retrieve(query, chunks, k=3):
    query_words = tokenize(query)

    results = []

    for chunk in chunks:
        chunk_words = tokenize(chunk["text"])

        score = len(query_words & chunk_words)

        results.append({
            **chunk,
            "score": score,
        })

    results.sort(
        key=lambda item: item["score"],
        reverse=True,
    )

    return results[:k]


# 6. EVALUATION QUESTIONS

EVALUATION_QUESTIONS = [
    ("My order is past the promised ETA.", "P01"),
    ("One of my ordered items is missing.", "P02"),
    ("The restaurant sent the wrong dish.", "P03"),
    ("The food quality was poor. What evidence is needed?", "P04"),
    ("Money was deducted but my order failed.", "P05"),
    ("Can I cancel after preparation has started?", "P06"),
    ("How will my approved refund be returned?", "P07"),
    ("Can an agent promise compensation immediately?", "P08"),
    ("What determines my membership benefits?", "P09"),
    ("How are delivery partner complaints investigated?", "P10"),
    ("Who handles unresolved customer disputes?", "P11"),
    ("How are suspicious repeated refund requests handled?", "P12"),
]


OUT_OF_SCOPE_QUESTIONS = [
    "Who invented the telephone?",
    "How do I solve a quadratic equation?",
    "What is the capital of Japan?",
]


def is_hit(results, expected_id, k):
    return any(
        expected_id in result["policy_ids"]
        for result in results[:k]
    )


def evaluate_retrieval(section_store, fixed_store):
    methods = {
        "Section semantic": lambda q: retrieve(
            q, k=3, store=section_store
        ),
        "Fixed-size semantic": lambda q: retrieve(
            q, k=3, store=fixed_store
        ),
        "Keyword baseline": lambda q: keyword_retrieve(
            q, section_store["chunks"], k=3
        ),
    }

    summary = {}
    details = []

    for method_name, search in methods.items():
        hit1 = 0
        hit3 = 0

        for question, expected in EVALUATION_QUESTIONS:
            results = search(question)

            correct1 = is_hit(results, expected, 1)
            correct3 = is_hit(results, expected, 3)

            hit1 += int(correct1)
            hit3 += int(correct3)

            details.append({
                "method": method_name,
                "question": question,
                "expected": expected,
                "retrieved": [
                    result["id"] for result in results
                ],
                "hit1": correct1,
                "hit3": correct3,
            })

        total = len(EVALUATION_QUESTIONS)

        summary[method_name] = {
            "hit_at_1": hit1 / total,
            "hit_at_3": hit3 / total,
        }

    return summary, details


# 7. VERIFY COSINE SIMILARITY

def verify_cosine(embeddings):
    rng = np.random.default_rng(42)

    differences = []

    for _ in range(30):
        i, j = rng.choice(
            len(embeddings),
            size=2,
            replace=False,
        )

        a = embeddings[i]
        b = embeddings[j]

        custom = cosine_sim(a, b)

        library = float(
            cosine_similarity(
                a.reshape(1, -1),
                b.reshape(1, -1),
            )[0, 0]
        )

        differences.append(abs(custom - library))

    max_difference = max(differences)

    assert max_difference <= 1e-6

    return max_difference


# 8. IDENTIFY MID-WORD CHUNK BOUNDARIES

def find_midword_examples(text, size=CHUNK_SIZE):
    examples = []

    for boundary in range(size, len(text), size):
        if (
            text[boundary - 1].isalnum()
            and text[boundary].isalnum()
        ):
            left = text[max(0, boundary - 20):boundary]
            right = text[boundary:boundary + 20]

            examples.append(
                f"{left} | {right}".replace("\n", " ")
            )

    return examples[:3]


# 9. MAIN PIPELINE

def main():
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    text = POLICY_PATH.read_text(encoding="utf-8")

    section_chunks = section_chunker(text)
    fixed_chunks = fixed_size_chunker(text)

    assert len(section_chunks) == 12

    assert [c["id"] for c in section_chunks] == [
        f"P{i:02d}" for i in range(1, 13)
    ]

    print("\n========== DOCUMENT CHUNKING ==========")
    print("Section chunks:", len(section_chunks))
    print("Fixed-size chunks:", len(fixed_chunks))

    examples = find_midword_examples(text)

    print("\nMid-word boundary examples:")

    for example in examples:
        print(example)

    section_store = create_store(section_chunks)
    fixed_store = create_store(fixed_chunks)

    assert section_store["embeddings"].shape == (12, 384)

    print("\n========== EMBEDDINGS ==========")

    print(
        "Section embeddings:",
        section_store["embeddings"].shape,
    )

    print(
        "Fixed-size embeddings:",
        fixed_store["embeddings"].shape,
    )

    save_store(section_store, "section")
    save_store(fixed_store, "fixed")

    load_store.cache_clear()

    difference = verify_cosine(
        section_store["embeddings"]
    )

    print("\n========== COSINE VERIFICATION ==========")
    print("Pairs tested: 30")
    print(f"Maximum difference: {difference:.10f}")
    print("Cosine verification: PASSED")

    summary, details = evaluate_retrieval(
        section_store,
        fixed_store,
    )

    print("\n========== RETRIEVAL EVALUATION ==========")

    for name, metrics in summary.items():
        print(
            f"{name}: "
            f"Hit@1={metrics['hit_at_1']:.4f}, "
            f"Hit@3={metrics['hit_at_3']:.4f}"
        )

    print("\n========== RELEVANCE SCORES ==========")

    score_records = []

    for question, expected in EVALUATION_QUESTIONS:
        top = retrieve(
            question, k=1, store=section_store
        )[0]

        score_records.append({
            "question": question,
            "expected": expected,
            "retrieved": top["id"],
            "score": top["score"],
            "in_scope": True,
        })

        print(
            f"{expected} -> {top['id']} | "
            f"{top['score']:.4f}"
        )

    for question in OUT_OF_SCOPE_QUESTIONS:
        top = retrieve(
            question, k=1, store=section_store
        )[0]

        score_records.append({
            "question": question,
            "expected": None,
            "retrieved": top["id"],
            "score": top["score"],
            "in_scope": False,
        })

        print(
            f"OUT OF SCOPE -> {top['id']} | "
            f"{top['score']:.4f}"
        )

    evaluation = {
        "summary": summary,
        "details": details,
        "relevance_scores": score_records,
    }

    (STORE_DIR / "evaluation.json").write_text(
        json.dumps(evaluation, indent=2),
        encoding="utf-8",
    )

    report = [
        "# Part D — Policy Retrieval and RAG",
        "",
        "## Document chunking",
        "",
        f"- Section chunks: {len(section_chunks)}",
        f"- Fixed-size chunks: {len(fixed_chunks)}",
        "- Fixed chunk size: 200 characters",
        "- Embedding dimension: 384",
        "",
        "### Mid-word boundary examples",
        "",
    ]

    report.extend(
        f"- `{example}`" for example in examples
    )

    report.extend([
        "",
        "Section-based chunking preserves policy IDs "
        "and complete policy meaning.",
        "",
        "Fixed-size chunking can split words, sentences "
        "and policy boundaries.",
        "",
        "## Cosine similarity verification",
        "",
        "- Pairs tested: 30",
        f"- Maximum absolute difference: {difference:.10f}",
        "- Tolerance: 1e-6",
        "- Result: Passed",
        "",
        "## Retrieval evaluation",
        "",
        "| Method | Hit@1 | Hit@3 |",
        "|---|---:|---:|",
    ])

    for name, metrics in summary.items():
        report.append(
            f"| {name} | "
            f"{metrics['hit_at_1']:.4f} | "
            f"{metrics['hit_at_3']:.4f} |"
        )

    report.extend([
        "",
        "### Question-level results",
        "",
        "| Method | Question | Expected | Retrieved | Hit@1 | Hit@3 |",
        "|---|---|---|---|---|---|",
    ])

    for row in details:
        retrieved = ", ".join(row["retrieved"])

        report.append(
            f"| {row['method']} | {row['question']} | "
            f"{row['expected']} | {retrieved} | "
            f"{int(row['hit1'])} | {int(row['hit3'])} |"
        )

    report.extend([
        "",
        "## Relevance score analysis",
        "",
        "| Question | Expected | Retrieved | Score |",
        "|---|---|---|---:|",
    ])

    for row in score_records:
        report.append(
            f"| {row['question']} | "
            f"{row['expected'] or 'Out of scope'} | "
            f"{row['retrieved']} | {row['score']:.4f} |"
        )

    report.extend([
        "",
        "## Limitations",
        "",
        "The policy document and evaluation questions "
        "are synthetic.",
        "",
        "The small evaluation set does not establish "
        "production-level retrieval reliability.",
        "",
        "Fixed-size chunks are labelled with every "
        "policy section they overlap.",
        "",
        "## RAG versus fine-tuning",
        "",
        "- Customer-care policies may change frequently.",
        "- RAG allows policy documents to be updated directly.",
        "- Updated documents can be embedded and re-indexed.",
        "- The embedding model need not be retrained.",
        "- Retrieved policy IDs provide traceable evidence.",
        "- Fine-tuning does not guarantee factual policy recall.",
        "- Refund-risk prediction is better suited to the "
        "trained Part B classifier.",
        "- RAG and trained predictive models therefore "
        "serve complementary purposes.",
    ])

    (DOCS_DIR / "rag_report.md").write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print("\nVector stores saved successfully.")
    print("Retrieval evaluation saved successfully.")
    print("Initial RAG report generated.")


if __name__ == "__main__":
    main()