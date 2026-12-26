import os

import ollama

from chunker import mark_row_clause
from citations import cite
from reranker import model as cross_encoder


# Any model pulled in Ollama works: set OLLAMA_MODEL to try another one.
DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:1b")

# 3 chunks and the prompt need about 800 tokens at most. A context of 2048
# is enough and uses less GPU memory than Ollama's default of 4096.
OPTIONS = {"temperature": 0, "num_ctx": 2048, "num_predict": 300}

# If the model still does not fit, set how many of its layers go on the GPU.
# The rest run on the CPU, which is slower.
if os.getenv("OLLAMA_GPU_LAYERS"):
    OPTIONS["num_gpu"] = int(os.environ["OLLAMA_GPU_LAYERS"])



# Generate Answer using Ollama


def generate_answer(question, reranked_results, model=DEFAULT_MODEL):

    # --------------------------------------------------------
    # Build context from RERANKED results 
    # --------------------------------------------------------

    sources = []

    for document, score in reranked_results[:3]:

        if isinstance(document, dict):
            text, metadata = document["text"], document["metadata"]
        else:
            text, metadata = document.page_content, document.metadata

        sources.append({
            "text": text,
            "page": metadata["page"],
            "clause": metadata["clause"],
            "title": metadata["title"],
        })

    context = "\n\n".join(
        mark_row_clause(source["text"], source["clause"]) for source in sources
    )

    # --------------------------------------------------------
    # Prompt (generic — no document-specific examples or values)
    # --------------------------------------------------------

    prompt = f"""You are a contract document question answering system.

Answer the question using ONLY information explicitly stated in the context below.

Rules:
- Do not guess.
- Do not use outside knowledge.
- Give a concise, direct answer.
- If the answer is not explicitly stated, say exactly: The answer is not available in the provided context.
- If the context contains a table with multiple columns of values, state clearly which column or row the answer comes from, so the source of the number is unambiguous.

Context:
{context}

Question:
{question}

Direct answer:"""

    # --------------------------------------------------------
    # Call Ollama
    # --------------------------------------------------------

    response = ollama.generate(
        model=model,
        prompt=prompt,
        think=False,  # answer directly; ignored by models that cannot think
        options=OPTIONS
    )

    answer = response["response"].strip()

    # --------------------------------------------------------
    # Return result. citation is None when the answer is a refusal
    # or when no text in the context supports it.
    # --------------------------------------------------------

    return {
        "answer": answer,
        "citation": cite(question, answer, sources, cross_encoder.predict),
    }
