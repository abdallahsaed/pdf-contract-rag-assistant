# Model comparison

**What:** the same 40 questions, prompt, retrieval and citation check with five local models. **Why:** in 12 of the 15 baseline mistakes the right text was already in front of the model, so the model was the weakest part.

Only models that could fit a 4 GB GPU (the development machine has a Quadro M1200) were tested.

## Results

Measured before the [chunking step](chunking.md), which improved the two Llama models further.

| Model | Answer accuracy | Answer precision | Citation precision | Citation recall | Citation F1 | Wrong answers with a citation |
|---|---|---|---|---|---|---|
| `llama3.2:1b` (current) | 0.562 (18/32) | 0.750 | 0.826 | 0.594 | 0.691 | 5 |
| `qwen3.5:2b` | 0.625 (20/32) | 0.909 | 0.864 | 0.594 | 0.704 | 2 |
| `gemma4:e2b` | 0.750 (24/32) | 0.774 | 0.800 | 0.750 | 0.774 | 7 |
| `qwen3.5:4b` | 0.750 (24/32) | **1.000** | **0.913** | 0.656 | 0.764 | **0** |
| `llama3.2:3b` | **0.812 (26/32)** | 0.867 | 0.833 | **0.781** | **0.806** | 4 |

All five refused all 8 questions that the contract does not answer. Retrieval is the same for every model: recall@3 0.906, MRR@5 0.801. Each metric is defined in [evaluation.md](evaluation.md).

## Speed and memory

Measured on a 4-core cloud CPU with no GPU, **not on the Quadro M1200**. Use it to compare the models with each other, not to predict speed on another machine.

| Model | Memory loaded | Reading | Writing |
|---|---|---|---|
| `llama3.2:1b` | 2.0 GB | 235 tokens/s | 30 tokens/s |
| `qwen3.5:2b` | 1.8 GB | 204 tokens/s | 16 tokens/s |
| `llama3.2:3b` | 2.9 GB | 122 tokens/s | 10 tokens/s |
| `gemma4:e2b` | 3.5 GB | 391 tokens/s | 11 tokens/s |
| `qwen3.5:4b` | 3.6 GB | 72 tokens/s | 8 tokens/s |

Memory is what Ollama reports with a 4096-token context.

## Choice

**`llama3.2:3b`**: the most correct answers, the best citation F1, and the lowest memory of the three stronger models. An earlier attempt to run it on the M1200 ran out of memory, so it becomes the default only after it is confirmed there.

**`qwen3.5:4b`** is the careful alternative. Every answer it gave was correct, but it refused 8 questions it should have answered, and it needs almost all of a 4 GB GPU.

## Running `llama3.2:3b` on a 4 GB GPU

It ran out of memory on the Quadro M1200 before. The app now asks Ollama for a 2048-token context instead of 4096, because the longest possible prompt is about 800 tokens.

| Setting | Memory loaded | First 40 questions | Held-out questions |
|---|---|---|---|
| Context 4096 | 2.9 GB | 28 / 32 | 17 / 22 |
| Context 2048 | 2.7 GB | 28 / 32 | 17 / 22 |

If it still does not fit, set `OLLAMA_GPU_LAYERS=18`. This keeps 18 of the 28 layers on the GPU and runs the rest on the CPU. By calculation the GPU part is then about 1.4 GB plus working memory. This was not measured on the M1200.

The lighter fallback is `qwen3.5:2b` (1.8 GB), but it answers only 12 of the 22 held-out questions. See [heldout.md](heldout.md) for that test.

Ollama supports the M1200 only with NVIDIA driver 570 or newer.

## Limits

- 32 answerable questions is a small set. The gap between the top three models is only 2 answers, so it could be chance. The gap between them and the 1B model is clear.
- The models were loaded from GGUF files on Hugging Face (4-bit Q4_K_M; the 1B model is 8-bit), without the vision part of Qwen and Gemma. The packages in the Ollama library include it and are larger: `qwen3.5:4b` is listed at up to 4.0 GB.
- Thinking mode is off, to keep answers fast.

## Run it

```
ollama pull llama3.2:3b
python evaluation.py --model llama3.2:3b
```
