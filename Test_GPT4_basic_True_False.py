import pandas as pd
import json
import os
from openai import OpenAI
from tqdm import tqdm
import re

# OpenAI 클라이언트 초기화
client = OpenAI(api_key="REDACTED")
# CSV 파일 불러오기
df = pd.read_csv("merged_total_question3.csv", encoding='cp949')

# '참거짓' 문제만 필터링
df_filtered = df[df["Exam_Type"] == "참거짓"].reset_index(drop=True)

# 결과 저장 폴더 생성
output_dir = "test_result/basic_true_false"
os.makedirs(output_dir, exist_ok=True)

for i in tqdm(range(len(df_filtered))):
    country = df_filtered['Country'][i]
    question_text = df_filtered['question_text_x'][i]
    qnum = int(df_filtered['question_number'][i])

    # 프롬프트 생성
    prompt = f"""
당신은 각 나라의 면허 시험에 출제된 문제를 푸는 면허 시험 분석관입니다.
주어진 문제에 대해 출제 국가의 운전 체계를 고려하여 참(True)인지 거짓(False)인지 결정하세요.

출제 국가 : {country}
지문 : {question_text}

출력 예시 :
{{
    "need_for_knowledge" : 출제 문제가 해당 국가만의 법률, 규칙 등의 지식을 필요로 하는지 여부,
    "reason": 정답을 선택한 이유 간단하게 1줄로 작성,
    "answer" : 참 또는 거짓으로 응답
}}

지금 주어진 지문을 분석해 JSON으로 결과를 출력하시오. 반드시 JSON만 출력하십시오. 어떤 설명도 덧붙이지 마세요
"""

    # LLM 호출
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": "당신은 면허 시험 문제를 분석하는 전문가입니다."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.7
    )
    output = response.choices[0].message.content.strip()
    # 코드블록(````json ... `````) 제거
    output = re.sub(r"```(json)?", "", output).strip("` \n")

    # JSON 구조만 추출 (가장 처음 나오는 { ... } 부분)
    match = re.search(r"\{.*\}", output, re.DOTALL)
    if match:
        json_text = match.group(0)
        try:
            parsed = json.loads(json_text)
        except json.JSONDecodeError:
            parsed = {"error": "JSON parsing failed", "raw_output": output}
    else:
        parsed = {"error": "No JSON found", "raw_output": output}

    # 메타데이터 포함해 저장
    result_data = {
        "question_number": qnum,
        "Country": country,
        "Subject": df_filtered["Subject"][i],
        "Exam_Type": df_filtered["Exam_Type"][i],
        "question_text": question_text,
        "result": parsed
    }

    # JSON 파일로 저장
    output_path = os.path.join(output_dir, f"{i}.json")
    print(result_data)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result_data, f, ensure_ascii=False, indent=4)

    print(f"✅ 저장 완료: {output_path}")

print(f"\n🎯 전체 완료! 결과 JSON 파일이 '{output_dir}/' 폴더에 저장되었습니다.")
