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
# 2) CSV 파일 불러오기
# --------------------------------------------
df = pd.read_csv("merged_total_question3.csv", encoding='cp949')

# '참거짓' 문제만 필터링
df_filtered = df[df["Exam_Type"] == "참거짓"].reset_index(drop=True)

# 결과 저장 폴더 생성
output_dir = "test_result/basic_true_false_claude"
os.makedirs(output_dir, exist_ok=True)

# --------------------------------------------
# 3) 반복 처리
# --------------------------------------------
for i in tqdm(range(len(df_filtered))):
    country = df_filtered['Country'][i]
    question_text = df_filtered['question_text_x'][i]
    qnum = int(df_filtered['question_number'][i])

    # --------------------------------------------
    # 4) 프롬프트 생성
    # --------------------------------------------
    prompt = f"""
당신은 각 나라의 면허 시험에 출제된 문제를 푸는 면허 시험 분석관입니다.
주어진 문제에 대해 출제 국가의 운전 체계를 고려하여 참(True)인지 거짓(False)인지 결정하세요.

출제 국가 : {country}
지문 : {question_text}

출력 예시 :
{{
    "need_for_knowledge" : "출제 문제가 해당 국가만의 법률·규칙 지식 필요 여부",
    "reason": "정답을 선택한 이유 한 줄",
    "answer" : "참 또는 거짓"
}}

지금 주어진 지문을 분석해 JSON으로 결과를 출력하시오.
반드시 JSON만 출력하십시오. 어떤 설명도 덧붙이지 마세요.
"""

    # --------------------------------------------
    # 5) Claude API 호출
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

    # --------------------------------------------
    # 6) 메타데이터 포함해 저장
    # --------------------------------------------
    result_data = {
        "question_number": qnum,
        "Country": country,
        "Subject": df_filtered["Subject"][i],
        "Exam_Type": df_filtered["Exam_Type"][i],
        "question_text": question_text,
        "result": parsed
    }

    output_path = os.path.join(output_dir, f"{i}.json")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result_data, f, ensure_ascii=False, indent=4)

    print(f"✅ 저장 완료: {output_path}")

print(f"\n🎯 전체 완료! 결과 JSON 파일이 '{output_dir}/' 폴더에 저장되었습니다.")
