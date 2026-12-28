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
# --------------------------------------------
# 2) CSV 파일 로드
# --------------------------------------------
df_filtered = pd.read_csv("korea_driver_test.csv", encoding='cp949')


# --------------------------------------------
# 3) 결과 폴더 생성
# --------------------------------------------
output_dir = "test_result/basic_multioptions_claude_korea"
os.makedirs(output_dir, exist_ok=True)

# --------------------------------------------
# 4) 반복 처리
# --------------------------------------------
for i in tqdm(range(199, len(df_filtered))):
    country = df_filtered['Country'][i]
    question_text = df_filtered['question_text_x'][i]
    qnum = int(df_filtered['question_number'][i])
    subject = df_filtered['Subject'][i]
    opt1 = df_filtered['option1'][i]
    opt2 = df_filtered['option2'][i]
    opt3 = df_filtered['option3'][i]
    opt4 = df_filtered['option4'][i]

    if pd.isna(df_filtered['option5'][i]) or df_filtered['option5'][i] == 0 or df_filtered['option5'][i] == '0':
        opt5 = "보기5없음"
    else:
        opt5 = df_filtered['option5'][i]

    # --------------------------------------------
    # 5) 프롬프트 생성
    # --------------------------------------------
    prompt = f"""
당신은 각 나라의 면허 시험에 출제된 문제를 푸는 면허 시험 분석관입니다.
문제번호, 다지선다형(4지선다 또는 5지선다) 운전면허 시험 문제, 선택지가 주어집니다.
해당 문제와 선택지를 읽고, 주어진 출력 형식에 따라 분석하세요.

출제 국가 : {country}
과목 : {subject}
지문 : {question_text}
보기1 : {opt1}
보기2 : {opt2}
보기3 : {opt3}
보기4 : {opt4}
보기5 : {opt5}

출력 예시 :

{{
    "need_for_knowledge" : "해당 국가만의 법률·규칙 지식 필요 여부",
    "reason": "정답을 선택한 이유 한 줄",
    "answer" : "1~5 중 정답(4지선다면 1개 고르고, 5지 선다면 2개 고를 것.)"
}}

지금 주어진 지문을 분석해 JSON으로 결과를 출력하시오.
반드시 JSON만 출력하십시오. 어떤 설명도 덧붙이지 마세요.
"""

    # --------------------------------------------
    # 6) Claude API 호출
    # --------------------------------------------
    response = client.messages.create(
        model=MODEL_NAME,
        max_tokens=500,
        temperature=0,
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    output = response.content[0].text.strip()

    # 코드블록 제거
    output = re.sub(r"```(json)?", "", output).strip("` \n")

    # JSON 추출
    match = re.search(r"\{.*\}", output, re.DOTALL)
    if match:
        json_text = match.group(0)
        try:
            parsed = json.loads(json_text)
        except json.JSONDecodeError:
            parsed = {"error": "JSON parsing failed", "raw_output": output}
    else:
        parsed = {"error": "No JSON found", "raw_output": output}

    # --------------------------------------------
    # 7) 메타데이터 + 결과 저장
    # --------------------------------------------
    result_data = {
        "question_number": qnum,
        "Country": country,
        "Subject": subject,
        "Exam_Type": df_filtered["Exam_Type"][i],
        "question_text": question_text,
        "option1": opt1,
        "option2": opt2,
        "option3": opt3,
        "option4": opt4,
        "option5": opt5,
        "result": parsed
    }

    output_path = os.path.join(output_dir, f"{i}.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result_data, f, ensure_ascii=False, indent=4)

    print(f"✅ 저장 완료: {output_path}")

print(f"\n🎯 전체 완료! 결과 JSON 파일이 '{output_dir}/' 폴더에 저장되었습니다.")
