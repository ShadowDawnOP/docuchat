import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
sys.path.append(str(Path(__file__).resolve().parent.parent / "backend"))

import config
from retrieve import get_embedding_model, get_chroma_collection, retrieve_relevant_chunks
from generate import generate_answer_with_citations


def load_test_set(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def evaluate_retrieval(retrieved_chunks: list[dict], expected_page) -> bool:
    if expected_page is None:
        return True  # nothing specific to retrieve for an unanswerable question
    retrieved_pages = {chunk["page_number"] for chunk in retrieved_chunks}
    return expected_page in retrieved_pages


def evaluate_answer(answer: str, expected_keywords: list[str], should_be_found: bool, answer_found: bool) -> bool:
    if answer_found != should_be_found:
        return False
    if not should_be_found:
        return True 
    answer_lower = answer.lower()
    return all(keyword.lower() in answer_lower for keyword in expected_keywords)


def run_evaluation(test_set: list[dict], collection, model) -> dict:
    results = []

    for item in test_set:
        retrieved_chunks = retrieve_relevant_chunks(
            item["question"], collection, model, top_k=config.TOP_K_RESULTS
        )
        retrieval_passed = evaluate_retrieval(retrieved_chunks, item["expected_page"])

        generation_result = generate_answer_with_citations(
            item["question"],
            retrieved_chunks,
            api_key=config.GEMINI_API_KEY,
            model_name=config.LLM_MODEL_NAME,
            max_output_tokens=config.MAX_ANSWER_TOKENS,
        )
        answer_passed = evaluate_answer(
            generation_result["answer"],
            item["expected_keywords"],
            item["should_be_found"],
            generation_result["answer_found"],
        )

        results.append({
            "question": item["question"],
            "retrieval_passed": retrieval_passed,
            "answer_passed": answer_passed,
            "actual_answer": generation_result["answer"],
            "expected_page": item["expected_page"],
            "retrieved_pages": sorted({c["page_number"] for c in retrieved_chunks}),
        })

    return results


def print_report(results: list[dict]) -> None:
    total = len(results)
    retrieval_score = sum(r["retrieval_passed"] for r in results)
    answer_score = sum(r["answer_passed"] for r in results)

    print(f"Retrieval accuracy: {retrieval_score}/{total} ({retrieval_score/total:.0%})")
    print(f"Answer accuracy:    {answer_score}/{total} ({answer_score/total:.0%})")

    print("\n--- Failures ---")
    failures = [r for r in results if not r["retrieval_passed"] or not r["answer_passed"]]
    if not failures:
        print("None.")
    for r in failures:
        print(f"\nQuestion: {r['question']}")
        if not r["retrieval_passed"]:
            print(f"  RETRIEVAL FAILED: expected page {r['expected_page']}, got pages {r['retrieved_pages']}")
        if not r["answer_passed"]:
            print(f"  ANSWER FAILED. Got: {r['actual_answer'][:150]}")


if __name__ == "__main__":
    test_set_path = Path(__file__).resolve().parent / "qa_test_set.json"
    test_set = load_test_set(test_set_path)

    print("Loading embedding model...")
    model = get_embedding_model()
    print("Opening ChromaDB collection...")
    collection = get_chroma_collection(config.CHROMA_DB_DIR)

    if collection.count() == 0:
        print("\nNo documents indexed. Run backend/retrieve.py on test_pdfs/normal.pdf first.")
        sys.exit(1)

    print(f"Running {len(test_set)} evaluation questions...\n")
    results = run_evaluation(test_set, collection, model)
    print_report(results)