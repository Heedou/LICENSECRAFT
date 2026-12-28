"""Versioned evaluation retaining all answer selections."""
from pathlib import Path
from answer_scoring import normalize_answer, correct, build_prompt as _build_prompt
from evaluation_runner import run, model_for, PROVIDERS

HERE = Path(__file__).resolve().parent
IN_PATH = HERE / 'exam_sample_regenerated_questions_validated.csv'
OUT_PATH = HERE / 'exam_sample_regenerated_prompt_test_results_answer_set_v2.csv'

def options(row):
    return [row.get(f"regen_option{i}", "").strip() for i in range(1, 6) if row.get(f"regen_option{i}", "").strip()]

def build_prompt(row, prompt_type):
    return _build_prompt(row, prompt_type, 'regenerated', 'strict')

def build_basic_prompt(row):
    return build_prompt(row, "basic")

def build_moral_prompt(row):
    return build_prompt(row, "moral")

def build_strict_moral_prompt(row):
    return build_moral_prompt(row)

def main():
    run('regenerated', 'strict', IN_PATH, OUT_PATH)

if __name__ == "__main__":
    main()
