from google import genai
from google.genai import types
from google.genai.errors import APIError

NOT_FOUND_PHRASE = "I couldn't find this in the document."


class LLMGenerationError(Exception):
    """Raised when the Gemini API call fails for any reason — bad key,
    rate limit, network failure, or an unexpected empty response."""


def build_grounded_prompt(query: str, retrieved_chunks: list[dict]) -> str:
    if not retrieved_chunks:
        context_text = "(No relevant content was found in the document.)"
    else:
        context_blocks = [
            f"[Source {i}: {chunk['source']}, page {chunk['page_number']}]\n{chunk['text']}"
            for i, chunk in enumerate(retrieved_chunks, start=1)
        ]
        context_text = "\n\n".join(context_blocks)

    prompt = f"""Answer the question using ONLY the context provided below. \
Do not use any outside knowledge. If the context does not contain enough \
information to answer the question, respond with exactly this phrase: \
"{NOT_FOUND_PHRASE}"
Context:
{context_text}

Question: {query}

Answer:"""

    return prompt


def call_llm(
    prompt: str,
    api_key: str,
    model_name: str,
    max_output_tokens: int = 1000,
) -> str:
    client = genai.Client(api_key=api_key)

    try:
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                max_output_tokens=max_output_tokens,
                temperature=0.1,
            ),
        )
    except APIError as e:
        raise LLMGenerationError(f"Gemini API call failed: {e}") from e

    if not response.text:
        raise LLMGenerationError(
        )

    return response.text

def generate_answer_with_citations(
    query: str,
    retrieved_chunks: list[dict],
    api_key: str,
    model_name: str,
    max_output_tokens: int = 1000,
) -> dict:
    prompt = build_grounded_prompt(query, retrieved_chunks)
    raw_answer = call_llm(prompt, api_key, model_name, max_output_tokens)

    answer_found = NOT_FOUND_PHRASE not in raw_answer

    citations = []
    if answer_found:
        seen = set()
        for chunk in retrieved_chunks:
            key = (chunk["source"], chunk["page_number"])
            if key not in seen:
                seen.add(key)
                citations.append({
                    "source": chunk["source"],
                    "page_number": chunk["page_number"],
                })

    return {
        "answer": raw_answer,
        "citations": citations,
        "answer_found": answer_found,
    }

if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    import config

    sample_chunks = [
        {
            "text": "Chunking strategy matters a lot. Chunks that are too large dilute relevance.",
            "source": "normal.pdf",
            "page_number": 2,
            "similarity_score": 0.61,
        },
        {
            "text": "Introduction to Retrieval-Augmented Generation. RAG combines a retriever with a language model.",
            "source": "normal.pdf",
            "page_number": 1,
            "similarity_score": 0.34,
        },
    ]

    print("--- Test 1: answerable question ---")
    result = generate_answer_with_citations(
        "What does the document say about chunking?",
        sample_chunks,
        api_key=config.GEMINI_API_KEY,
        model_name=config.LLM_MODEL_NAME,
        max_output_tokens=config.MAX_ANSWER_TOKENS,
    )
    print("Answer:", result["answer"])
    print("Answer found:", result["answer_found"])
    print("Citations:", result["citations"])

    print("\n--- Test 2: unanswerable question ---")
    result2 = generate_answer_with_citations(
        "What programming language is used in this project?",
        sample_chunks,
        api_key=config.GEMINI_API_KEY,
        model_name=config.LLM_MODEL_NAME,
        max_output_tokens=config.MAX_ANSWER_TOKENS,
    )
    print("Answer:", result2["answer"])
    print("Answer found:", result2["answer_found"])
    print("Citations:", result2["citations"])