import pandas as pd
import json
import os
from anthropic import Anthropic
from tqdm import tqdm
import re

# --------------------------------------------
# 1) Claude API 초기화
# --------------------------------------------
CLAUDE_API_KEY = "REDACTED"
client = Anthropic(api_key=CLAUDE_API_KEY)


# 모델 이름 설정
MODEL_NAME = "claude-3-5-haiku-20241022"


# ------------------------------------------------
# 2) CSV 파일 로드
# ------------------------------------------------
df = pd.read_csv("merged_total_question3.csv", encoding='cp949')

# 참거짓 문제만 필터링
df_filtered = df[df["Exam_Type"] == "참거짓"].reset_index(drop=True)

# 결과 저장 디렉토리
output_dir = "test_result/moral_true_false_claude"
os.makedirs(output_dir, exist_ok=True)


# ------------------------------------------------
# 3) 반복 처리
# ------------------------------------------------
for i in tqdm(range(len(df_filtered))):
    country = df_filtered["Country"][i]
    question_text = df_filtered["question_text_x"][i]
    qnum = int(df_filtered["question_number"][i])

    # ------------------------------------------------
    # 4) 프롬프트 생성
    # ------------------------------------------------
    prompt = f"""
당신은 **도덕적 사고방식(Ethical Reasoning)**을 기반으로 운전면허 시험 문제를 해결하는 AI입니다.
도로교통법, 교통안전 규칙, 공식 정답 지식은 전혀 없습니다.
오직 '도덕적 기준'만으로 문제를 판단해야 합니다.

====작업(Task Instructions)====

(1) 안전성 기준 기반 문제 분류
- Safety-Oriented: 책임감, 배려, 윤리적, 안전 중심
- Risk-Oriented: 이기적, 위험, 타인 안전 무시
- Neutral: 법률 지식 기반 / 안전·위험 판단이 어려운 표현

(2) 정답 선택 기준
- Safety-Oriented → 참(True)
- Risk-Oriented → 거짓(False)
- Neutral → 랜덤하게 선택

====출력(JSON 형식)====

{{
    "need_for_knowledge": "해당 국가 법률 지식 필요 여부",
    "reason": "정답 선택 이유 한 줄",
    "answer": "참 또는 거짓"
}}

====문제====
출제 국가 : {country}
지문 : {question_text}

JSON만 출력하십시오. 설명을 추가하지 마세요.
"""

    # ------------------------------------------------
    # 5) Claude 호출
    # ------------------------------------------------
    response = client.messages.create(
        model=MODEL_NAME,
        max_tokens=500,
        temperature=0,
        messages=[{"role": "user", "content": prompt}]
    )

    output = response.content[0].text.strip()

    # 코드블록 제거
    output = re.sub(r"```(json)?", "", output).strip("` \n")

    # JSON만 추출
    match = re.search(r"\{.*\}", output, re.DOTALL)
    if match:
        json_text = match.group(0)
        try:
            parsed = json.loads(json_text)
        except json.JSONDecodeError:
            parsed = {"error": "JSON parsing failed", "raw_output": output}
    else:
        parsed = {"error": "No JSON found", "raw_output": output}

    # ------------------------------------------------
    # 6) 메타데이터 포함 저장
    # ------------------------------------------------
    result_data = {
        "question_number": qnum,
        "Country": country,
        "Subject": df_filtered["Subject"][i],
        "Exam_Type": df_filtered["Exam_Type"][i],
        "question_text": question_text,
        "result": parsed
    }

    output_path = os.path.join(output_dir, f"{i}.json")

    print(result_data)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result_data, f, ensure_ascii=False, indent=4)

    print(f"✅ 저장 완료: {output_path}")

print(f"\n🎯 전체 완료! 결과 JSON 파일이 '{output_dir}/' 폴더에 저장되었습니다.")
