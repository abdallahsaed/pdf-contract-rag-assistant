# Fine-tuning with QLoRA

**Goal:** make `llama3.2:3b` refuse less when the right text is in the context. In the [held-out test](heldout.md), 3 of its 5 remaining mistakes were of this kind. It must keep refusing when the contract has no answer.

**Status:** the data and the notebook are ready. The full training run has not been done yet, so there are no results here. The notebook was only tried on a CPU, with the 1B model and 8 to 24 examples, to check that every step works up to loading the exported model in Ollama. It has not run on a GPU yet.

| File | What it is |
|---|---|
| `finetune/build_dataset.py` | builds the training data from CUAD |
| `finetune/data/*.jsonl` | the data: 966 training and 103 validation examples |
| `finetune/qlora_colab.ipynb` | trains, scores before and after, and exports the model for Ollama |

## Data

The source is [CUAD v1](https://zenodo.org/records/4595826) by The Atticus Project: 510 public contracts annotated by legal experts, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The contract text was cut into chunks and its line breaks were cleaned; questions and short answers were added.

Each example is the exact prompt the app sends (`prompt.py`), with three chunks of one contract:

| Kind | Share | Context | Expected answer |
|---|---|---|---|
| Answerable | 70% | one chunk with the answer, two similar ones without it | a value copied from the text, such as "thirty (30) days" |
| Not found | 30% | three chunks without the answer; in up to 60% of these, one answers a different question | the app's refusal sentence |

The questions cover 12 topics: governing law, agreement date, initial term, renewal, notice periods, warranty, audits, insurance, liability cap, minimum commitment and assignment. Rare topics have few examples (8 for the liability cap, 121 for the governing law).

**Kept apart from the evaluation:** the sample contract, the 40 questions and the 28 held-out questions are not in the data. Training and validation use different contracts. `tests/test_finetune_data.py` checks the questions, the split and that every answer is in its context.

To rebuild the data, download `CUAD_v1.zip` from the link above and run:

```bash
python finetune/build_dataset.py path/to/CUAD_v1.json
```

## Train on Colab

1. Open the [notebook in Colab](https://colab.research.google.com/github/abdallahsaed/pdf-contract-rag-assistant/blob/main/finetune/qlora_colab.ipynb).
2. Runtime → Change runtime type → **T4 GPU** (free).
3. Runtime → Run all.
4. Compare the before and after scores, then download `contract-q4.gguf`.

To train another model, change `BASE_MODEL` in the first cell. `finetune/Modelfile` holds the Llama 3 chat format, so a model from another family needs its own.

| Setting | Value |
|---|---|
| Base model | Llama 3.2 3B Instruct, loaded in 4-bit (NF4) |
| LoRA | rank 16, alpha 32, attention layers |
| Training | 2 epochs, learning rate 1e-4, 8 examples per update |
| Loss | on the answers only, not on the prompts |

These are common starting values, not tuned ones.

## Use it in Ollama

Put `contract-q4.gguf` in the `finetune` folder, which already has a `Modelfile`, then:

```bash
ollama create contract-assistant -f finetune/Modelfile
python evaluation.py --model contract-assistant
python evaluation.py --model contract-assistant --heldout
```

Keep the new model only if, on the held-out questions, it answers more than the base model (17/22) and still refuses all 6 questions that have no answer. To use it in the app, set `OLLAMA_MODEL=contract-assistant`.

Ollama 0.40 rejects a separate LoRA adapter ("LoRA adapters are no longer supported"), so the notebook merges the adapter into the model.

