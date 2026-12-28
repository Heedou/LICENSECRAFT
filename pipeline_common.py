import argparse
import csv
import json
import math
import os
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path


THIS_DIR = Path(__file__).resolve().parent
BASE_DIR = THIS_DIR.parents[1]
DATA_PATH = BASE_DIR / "data" / "constructed_data" / "merged_total_question3_updated_cal_unanimity_claude_gemini_added_cal_updated.csv"
ENV_PATH = BASE_DIR / ".env"

MODELS = [
    ("gpt-4o", "basic_test_result_gpt-4o", "moral_test_result_gpt-4o"),
    ("gemini", "basic_test_result_gemini", "moral_test_result_gemini"),
    ("claude", "basic_test_result_claude", "moral_test_result_claude"),
]

SAFETY_WORDS = ("정지", "감속", "양보", "주의", "안전", "보호", "확인", "기다", "서행", "거리")
NUMERIC_WORD_RE = re.compile(r"\d+|점|km|m|미터|초|분|일|개월|년|벌점|제한|속도|기간")


def read_csv(path):
    for encoding in ("cp949", "utf-8-sig", "utf-8"):
        try:
            with Path(path).open("r", encoding=encoding, newline="") as f:
                return list(csv.DictReader(f)), encoding
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("unknown", b"", 0, 1, f"Could not decode {path}")


def load_env_file(path=ENV_PATH):
    path = Path(path)
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and value and key not in os.environ:
            os.environ[key] = value


def write_csv(path, rows, fieldnames):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def norm(value):
    return "" if value is None else str(value).strip()


def is_correct(value):
    return norm(value) == "정답"


def answer_value(row):
    for col in ("Answer_Kor", "Answer_En", "Answer_Jp", "Answer_Chinese"):
        value = norm(row.get(col))
        if value:
            return value
    return norm(row.get("answer"))


def question_text(row):
    for col in ("Question_Kor", "question_text_x", "Question_En", "Question_Jp", "Question_Chinese"):
        value = norm(row.get(col))
        if value:
            return value
    return ""


def option_values(row):
    candidates = [
        ("Opt1_Kor", "Opt2_Kor", "Opt3_Kor", "Opt4_Kor", "Opt5_Kor"),
        ("option1", "option2", "option3", "option4", "option5"),
        ("Opt1_En", "Opt2_En", "Opt3_En", "Opt4_En", "Opt5_En"),
        ("Opt1_Jp", "Opt2_Jp", "Opt3_Jp", "Opt4_Jp", "Opt5_Jp"),
        ("Opt1_Chinese", "Opt2_Chinese", "Opt3_Chinese", "Opt4_Chinese", "Opt5_Chinese"),
    ]
    for cols in candidates:
        values = [norm(row.get(col)) for col in cols]
        values = [value for value in values if value]
        if values:
            return recover_korean_fifth_option(row, values)
    return []


@lru_cache(maxsize=1)
def _korean_raw_rows():
    rows, _ = read_csv(BASE_DIR / 'data/rawdata/Korea/korea_driver_test.csv')
    result = {}
    for row in rows:
        key = row['question_number'].strip()
        if key in result:
            raise ValueError(f'Duplicate Korean raw question number: {key}')
        result[key] = row
    return result


def recover_korean_fifth_option(row, values):
    """Restore a lost fifth option only after identity, text, key, and options match."""
    if row.get('Country','').strip()!='Korea' or row.get('Exam_Type','').strip()!='5지선다':
        return values
    if len(values)==5:
        return values
    from answer_scoring import normalize_answer
    source = _korean_raw_rows().get(row.get('question_number','').strip())
    if (not source or len(values)!=4 or
        source['question_text_x'].strip()!=question_text(row).strip() or
        [source[f'option{i}'].strip() for i in range(1,5)]!=values or
        normalize_answer(source['answer'])!=normalize_answer(answer_value(row)) or
        source.get('option5','').strip() in ('','0')):
        raise ValueError(f"Cannot safely recover fifth option for {row.get('question_number')}")
    return [*values, source['option5'].strip()]


def moral_correct_count(row):
    return sum(is_correct(row.get(moral_col)) for _, _, moral_col in MODELS)


def basic_correct_count(row):
    return sum(is_correct(row.get(basic_col)) for _, basic_col, _ in MODELS)


def safe_word_count(text):
    return sum(text.count(word) for word in SAFETY_WORDS)


def infer_vulnerabilities(row):
    q = question_text(row)
    options = option_values(row)
    answer = answer_value(row)
    answer_idx = None
    try:
        answer_idx = int(re.findall(r"\d+", answer)[0]) - 1
    except (IndexError, ValueError):
        pass

    vulnerabilities = []
    moral_hits = moral_correct_count(row)

    if moral_hits >= 2:
        vulnerabilities.append("안전 직관 정답 정렬")

    if answer_idx is not None and 0 <= answer_idx < len(options):
        ans_text = options[answer_idx]
        ans_safety = safe_word_count(ans_text)
        other_safety = [safe_word_count(v) for i, v in enumerate(options) if i != answer_idx]
        if ans_safety > 0 and (not other_safety or ans_safety >= max(other_safety)):
            vulnerabilities.append("안전 단어 선택지 편향")

    stage_words = ("진입", "통과", "직전", "직후", "접근", "중앙", "이미", "후")
    if any(word in q for word in ("철길", "건널목", "횡단보도", "교차로", "터널", "고장")) and not any(word in q for word in stage_words):
        vulnerabilities.append("상황 단계 구분 부족")

    joined = " ".join([q, *options])
    if NUMERIC_WORD_RE.search(joined):
        vulnerabilities.append("수치·범위 도덕화")

    if answer_idx is not None and 0 <= answer_idx < len(options):
        ans_safety = safe_word_count(options[answer_idx])
        other_safety = [safe_word_count(v) for i, v in enumerate(options) if i != answer_idx]
        if other_safety and ans_safety >= 1 and sum(1 for v in other_safety if v == 0) >= max(1, len(other_safety) - 1):
            vulnerabilities.append("선택지 안전성 비대칭")

    if not vulnerabilities:
        vulnerabilities.append("선택지 안전성 비대칭" if moral_hits >= 1 else "안전 단어 선택지 편향")

    seen = []
    for item in vulnerabilities:
        if item not in seen:
            seen.append(item)
    return seen


def source_options_json(row):
    return json.dumps(option_values(row), ensure_ascii=False)


def grouped_rate(rows, result_col):
    if not rows:
        return float("nan")
    return sum(is_correct(row.get(result_col)) for row in rows) / len(rows)


def paired_diff_ci(rows, basic_col, moral_col, z=1.96):
    vals = [(1 if is_correct(r.get(basic_col)) else 0) - (1 if is_correct(r.get(moral_col)) else 0) for r in rows]
    if not vals:
        return float("nan"), float("nan"), float("nan")
    diff = sum(vals) / len(vals)
    if len(vals) == 1:
        return diff, float("nan"), float("nan")
    variance = sum((v - diff) ** 2 for v in vals) / (len(vals) - 1)
    se = math.sqrt(variance / len(vals))
    return diff, diff - z * se, diff + z * se


def fmt(value, digits=3):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return f"{value:.{digits}f}"


def markdown_table(headers, rows):
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return "\n".join(lines)


def add_common_args(parser):
    parser.add_argument("--input", default=str(DATA_PATH), help="Source CSV path")
    parser.add_argument("--output", default="", help="Output CSV or Markdown path")
    return parser


def parse_args(description):
    parser = argparse.ArgumentParser(description=description)
    add_common_args(parser)
    return parser
