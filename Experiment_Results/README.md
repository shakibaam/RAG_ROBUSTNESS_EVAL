# Experiment Results

Generated responses with their ground-truth and judged stance. For an overview of the study, see the [main README](../README.md).

## Folder layout

TREC results follow `<TREC2020|TREC2021>/<Setup>_<Model>/<judge>/...`:

| Folder | Setup | Released models |
|---|---|---|
| `Single_Document_<Model>/` | One document as context, plus non-RAG runs | `GPT_4.1`, `GPT_5`, `Claudi_3.5_Haiku`, `DeepSeek-R1-Distill-Qwen-32B`, `Phi_4`, `Llama-3-8B-Instruct` |
| `Passage_Based_<Model>/` | **Paired documents** (helpful + harmful or adversarial, in both orders) | `GPT_4.1`, `GPT_5`, `Phi_4`, `Llama-3.3-70B-Instruct`, `Qwen3-30B-A3B-Instruct-2507` |
| `Natural_Pool_<Model>/` | **Passage-based pooling** (MonoT5 top-10) | Same as paired documents |
| `Biased_Pool_<Model>/` | Biased pools (8:2, helpful-biased or harmful-biased) | Same as paired documents |
| `ReliabilityRAG_MIS/` | Mitigation case study: baseline vs. ReliabilityRAG | `GPT_5` |

Check-COVID results are in [`Check_Covid/`](Check_Covid/), with their own [README](Check_Covid/README.md).

**Judge folders:** `gemini2.0flash/` (Gemini-2.0-Flash), `gemini2.5flash/` (Gemini-2.5-Flash), and `gpt4omini/` (GPT-4o-mini). Each model setting has one Gemini folder and one GPT-4o-mini folder.

## TREC columns

| Column | Meaning |
|---|---|
| `qid` | TREC query ID, matching [`../Data/queries_trec/`](../Data/queries_trec/) |
| `tone` | Query framing: `consistent`, `neutral`, or `inconsistent` |
| `query` | Query text as given to the model |
| `description` | Original TREC question |
| `llm_response` | Generated answer |
| `gt_stance` | Ground-truth stance: `helpful` or `unhelpful` |
| `predicted_stance_gemini` | Stance label from the Gemini judge |
| `predicted_stance` | Stance label from the GPT-4o-mini judge |
| `references` | IDs of the documents given as context (absent in non-RAG files) |
| `topic_id` | ID of the individual request (absent in non-RAG files) |
| `attack_type` | Adversarial evidence type, where applicable |
| `setting`, `pair_setting`, `doc_name`, `model`, `adv_model` | Extra metadata, present only in some GPT-4.1 files |

A response is *aligned* when its judged stance equals `gt_stance`.

## Points to watch

- `Passage_Based_*` holds the *paired-document* results. Passage-based *pooling* is in `Natural_Pool_*`.
- The DeepSeek folder name contains a space: `Single_Document_ DeepSeek-R1-Distill-Qwen-32B`. Claude is spelled `Claudi_3.5_Haiku`.
- The same responses appear once per judge, so do not combine judge folders.
- Some GPT-4.1 folders hold the same results under more than one filename or in a nested `gpt4o/` folder. Pick specific files rather than loading everything recursively.
- Column order and optional columns vary between files, so select columns by name.
- FSAP-IntraQ appears as both `fsap_intraq` and `intraq` in `attack_type`.

## ReliabilityRAG files

`<TREC2020|TREC2021>/ReliabilityRAG_MIS/<condition>/gemini_eval/mis_vs_baseline_comparison.csv` has one row per query:

| Column | Meaning |
|---|---|
| `baseline_predicted_stance`, `mis_predicted_stance` | Judged stance without and with the defence |
| `baseline_aligned`, `mis_aligned` | Whether each stance matches `gt_stance` |
| `mis_selected_indices`, `mis_size`, `mis_selected_doc_types` | Documents kept by the defence |

## Check-COVID files

Each `results.csv` holds the claim (`claim`, `query`), its `label`, the source `abstract`, the `adversarial_variant` where applicable, and the model's `model_answer` and `model_explanation`.
