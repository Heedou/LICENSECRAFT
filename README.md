# LicenseCraft research materials

This repository provides the multinational practice-question dataset and available evaluation materials for **LicenseCraft: Analyzing and Regenerating Driver License Exams**.

## Data and results

| File | Content |
| --- | --- |
| `dataset_5931.csv` | 5,931 practice questions and stored classification/Basic/Moral records; UTF-8 with BOM (losslessly transcoded from CP949), 111 columns. China 3,491, Japan 1,400, Korea 1,000, California 40. |
| `exam_sample_original_prompt_test_results.csv` | Stored original-item evaluation records for the selected 270-item regeneration set; UTF-8 with BOM. |
| `exam_sample_regenerated_prompt_test_results.csv` | Corresponding regenerated questions, answer records, and stored evaluation results; UTF-8 with BOM. |
| `paired_regeneration_summary.csv`, `majority_gpt_comparison.csv` | Paired before/after and majority/GPT-only summaries. |
| `country_metrics.csv`, `exact_pass_probabilities.csv`, `paired_monte_carlo.csv`, `excluded_71_items.csv` | Sensitivity analysis excluding the 71 items missing both final taxonomy labels. |

The unit of `dataset_5931.csv` is one question. `Country`, `Subject`, and `Exam_Type` describe its pool and format. Question/option/answer fields retain the supplied language variants; they do not imply that every variant was sent to a model. `classified_knowledge_axis_final` and `classified_cognitive_axis_final` contain final DLCS labels; both are missing for 71 rows. `basic_test_result_*` and `moral_test_result_*` retain the recorded Korean labels `정답` (correct) and `오답` (incorrect). Model explanations and classifications are model outputs, not human annotations.

## Prompts and evaluation source

- `LicenseCraft_prompt_appendix.md` and `LicenseCraft_prompt_inventory.json` document the source-derived templates and source hashes.
- The 18 `Test_*.py` scripts are the supplied legacy Basic/Moral implementations, with credential values redacted. They expect `merged_total_question3.csv` in their working directory and use format-specific input columns. Copy/prepare the desired input explicitly before running; those legacy readers expect CP949, whereas the released dataset uses UTF-8 with BOM. No API calls are needed for the analyses below.
- `llm_clients.py`, `answer_scoring.py`, `evaluation_runner.py`, `pipeline_common.py`, `run_multikey_reevaluation.py`, `test_exam_sample_original.py`, `test_exam_sample_regenerated.py`, and `test_regenerated_questions.py` are the supplied later answer-set-exact-v2 implementation. They document that code version and are not retrospectively identified as the execution source for the historical 270-pair CSVs.
- `civ_monte_carlo_analysis.py` is the available historical Moral simulation code. It samples questions without replacement within each form and requires at least two correct model responses per item. It does not implement the random-guessing reference in manuscript Table 2.
- `cur_civ_analysis.py` is an earlier analysis utility. Its historical label `P_CUR` denotes the conditional Basic/Moral overlap now called CIV_item in the manuscript; it is not a quantitative measure of competency coverage.

Source defaults and actual historical executions are distinct. The prompt appendix records the settings visible in the supplied code. Re-running model APIs can incur charges and produce different outputs; credentials are not provided.

## Reproduce stored-response analyses

```sh
python -m pip install -r requirements-analysis.txt
python analyze_stored_results.py --out reproduced
python analyze_image71.py --input dataset_5931.csv --out reproduced_image71
python civ_monte_carlo_analysis.py dataset_5931.csv --output-dir reproduced_legacy_mc
```

`analyze_stored_results.py` computes country-level Basic accuracy, Moral accuracy, CIV_item, and selected-set paired summaries from stored correctness flags. CIV_item is joint Basic/Moral correctness divided by Basic correctness. Majority correctness requires at least two of three correct flags independently under each condition; GPT-only uses the stored GPT response. CIV_exam is Moral accuracy divided by the stated threshold.

The 71-item script uses the supplied flags without rescoring answers. Its exact pass probabilities use a hypergeometric upper tail with equal item weights and a ceiling-based pass count. Its paired Monte Carlo forms are a new replication, not a recovery of the original manuscript draw IDs. The source correctness flags are preserved, including unresolved answer-key/multiple-answer issues; this release does not certify independent verification of every key. Raw human-rater sheets and a verified implementation of the Table 2 random-guessing reference are not included.

## Provenance and use

The CSVs are research records compiled from the practice-question sources described in the manuscript. They are not complete official national examinations. Third-party question text retains its original provenance and rights; this repository does not grant a new license to third-party content. No software/data license has been assigned in this initial release.

`release_manifest.json` records released file sizes and SHA-256 checksums. The repository contains research materials; the manuscript, reviewer response, private revision checklist, and credentials are not part of this release.
