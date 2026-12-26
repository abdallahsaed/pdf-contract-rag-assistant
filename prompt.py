"""
prompt.py
The prompt sent to the LLM. It is shared by the app and by the fine-tuning
data, so the model is trained on exactly what it sees in use.
"""

REFUSAL = "The answer is not available in the provided context."


def build_prompt(context, question):
    return f"""You are a contract document question answering system.

Answer the question using ONLY information explicitly stated in the context below.

Rules:
- Do not guess.
- Do not use outside knowledge.
- Give a concise, direct answer.
- If the answer is not explicitly stated, say exactly: {REFUSAL}
- If the context contains a table with multiple columns of values, state clearly which column or row the answer comes from, so the source of the number is unambiguous.

Context:
{context}

Question:
{question}

Direct answer:"""
