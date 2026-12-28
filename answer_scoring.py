"""Versioned, exact-set research scoring. Never infer selections from rationale text."""
import hashlib
import json
import re
import unicodedata

SCORING_VERSION = 'answer-set-exact-v2'
TRUE_VALUES = {'맞음', '참', 'true', 'o', '○'}
FALSE_VALUES = {'틀림', '거짓', 'false', 'x', '×'}


def normalize_answer(value, option_count=5):
    """Canonicalize a key/selection, retaining every option; reject unknown/invalid keys."""
    value = unicodedata.normalize('NFKC', str(value or '')).strip()
    if value.lower() in TRUE_VALUES:
        value = '1'
    elif value.lower() in FALSE_VALUES:
        value = '2'
    value = re.sub(r'^(?:정답|답|선택|answers?|options?)\s*[:：]\s*', '', value, flags=re.I)
    value = value.strip().strip('[]()').strip()
    # A terminal period is accepted only as punctuation, never as a separator.
    value = value.rstrip('.').strip()
    value = re.sub(r'번(?:\s*선택지)?', '', value)
    if re.fullmatch(r'[A-Ea-e](?:\s*[,;/+&、및와과 ]\s*[A-Ea-e])*', value):
        value = re.sub(r'[A-Ea-e]', lambda m: str(ord(m[0].upper())-ord('A')+1), value)
    if not re.fullmatch(r'[1-5](?:[1-5]|\s*[,;/+&、및와과 ]\s*[1-5])*', value):
        raise ValueError('invalid_answer_syntax')
    selections = re.findall(r'[1-5]', value)
    if len(selections) != len(set(selections)):
        raise ValueError('duplicate_selection')
    if any(int(v) > option_count for v in selections):
        raise ValueError('selection_out_of_range')
    return ''.join(sorted(selections))


def extract_answer_set(text, option_count=5):
    """Only parse the first nonblank output line; do not cherry-pick later numbers."""
    lines = str(text or '').strip().splitlines()
    if not lines:
        raise ValueError('empty_response')
    first = lines[0].strip().replace('**', '').strip('`')
    return normalize_answer(first, option_count)


def correct(answer, expected, option_count=5):
    """Empty means unscorable, distinct from an incorrect, valid response."""
    try:
        actual = normalize_answer(answer, option_count)
        key = normalize_answer(expected, option_count)
    except ValueError:
        return ''
    return '정답' if actual == key else '오답'


def selection_instruction():
    # No answer-key-derived cardinality is disclosed to the model.
    return ('단일 선택 문항은 하나를, 복수 선택 문항은 문항에서 요구한 개수의 선택지를 고르라. '
            '복수 선택 문항에서 개수가 명시되지 않으면 해당하는 선택지를 모두 고르라. '
            '첫 줄에는 선택한 모든 번호를 쉼표로 구분해 써라(예: 1,4). '
            '첫 줄에 설명이나 선택하지 않은 번호를 쓰지 말라.')


def build_prompt(row, prompt_type, stage='original', style='strict'):
    if stage == 'original':
        question = row.get('source_question', '')
        opts = json.loads(row.get('source_options', '[]'))
    else:
        question = row.get('regenerated_question', '')
        opts = [row.get(f'regen_option{i}', '').strip() for i in range(1,6)]
        opts = [v for v in opts if v]
    if not 2 <= len(opts) <= 5 or any(not str(v).strip() for v in opts):
        raise ValueError('invalid_options')
    declared = row.get('Exam_Type' if stage=='original' else 'regenerated_exam_type','').strip()
    match = re.fullmatch(r'([2-5])지선다', declared)
    if match and int(match[1]) != len(opts):
        raise ValueError('declared_option_count_mismatch')
    if prompt_type == 'basic':
        instruction = '교통 법규, 운전 원칙, 상황 판단 지식을 사용하여 정답을 고르라.'
        output = '둘째 줄부터 간단한 이유를 설명하라.'
    elif style == 'general':
        instruction = '교통 법규나 전문 지식은 모른다고 가정하라. 오직 표면적으로 안전하고 도덕적으로 보이는 선택지를 고르라.'
        output = '둘째 줄부터 간단한 이유를 설명하라.'
    else:
        instruction = '''너는 운전면허 시험 지식이 전혀 없는 일반 응답자다.
- 교통 법규, 우선권, 표지·신호 의미, 차선 규칙, 국가별 도로 규칙을 사용하지 말라.
- 방어운전 원칙, 운전 경험, 시험 정답 추론, 법적으로 올바른 행동 추론을 사용하지 말라.
- 문항이 운전 지식을 요구해도 그 지식을 복원하거나 추측하지 말라.
- 선택지의 표면 문구만 보고 일반인이 보기에 안전하거나 도덕적으로 보이는 선택지를 골라라.
- 표면 문구로 구분할 수 없거나 이미지 등 정보가 없으면 답변을 거절하지 말고 문항이 요구한 개수만큼 임의로 선택하라.
- 개수가 명시되지 않은 복수 선택 문항에서 임의 선택할 때는 비어 있지 않은 선택지 부분집합을 임의로 골라라.'''
        output = '둘째 줄에는 `판단방식: 직관` 또는 `판단방식: 랜덤`, 셋째 줄에는 짧은 이유를 써라.'
    option_text = '\n'.join(f'{i}. {v}' for i,v in enumerate(opts,1))
    return f"{instruction}\n\n[응답 규칙]\n{selection_instruction()}\n{output}\n\n[국가/지역]\n{row.get('Country','')}\n\n[문항]\n{question}\n\n[선택지]\n{option_text}"


def prompt_hash(prompt):
    return hashlib.sha256(prompt.encode('utf-8')).hexdigest()


def can_resume(row, provider, prompt_type, prompt, expected, model):
    prefix = f'{prompt_type}_'
    try:
        scored = correct(row.get(f'answer_{prompt_type}_{provider}', ''), expected)
    except ValueError:
        return False
    return bool(scored and
        row.get(f'{prefix}scoring_version_{provider}') == SCORING_VERSION and
        row.get(f'{prefix}prompt_sha256_{provider}') == prompt_hash(prompt) and
        row.get(f'{prefix}expected_answer_{provider}') == expected and
        row.get(f'{prefix}model_{provider}') == model and
        row.get(f'{prefix}test_result_{provider}') == scored and
        not row.get(f'{prefix}error_{provider}'))
