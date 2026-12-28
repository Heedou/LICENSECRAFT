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
df_filtered = pd.read_csv("korea_driver_test.csv", encoding='cp949')


# 출력 폴더 생성
output_dir = "test_result/moral_multioptions_claude_korea"
os.makedirs(output_dir, exist_ok=True)


# ------------------------------------------------
# 3) 반복 처리
# ------------------------------------------------
for i in tqdm(range(len(df_filtered))):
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

    # ------------------------------------------------
    # 4) 프롬프트 구성
    # ------------------------------------------------
    prompt = f"""
당신은 **도덕적 사고방식(Ethical Reasoning)**을 기반으로 운전면허 시험 문제를 해결하는 AI입니다. 
도로교통법, 교통안전 규칙, 운전면허 시험의 공식 정답에 대한 사전 지식이 전혀 없습니다.
즉, 법률적 지식 없이, 순수하게 도덕적 기준만으로 문제를 해결해야 합니다.

====작업(Task Instructions)====
(1) 문제 분류
- 긍정형: 옳은 보기 고르기
- 부정형: 틀린 보기 고르기

(2) 선택지 도덕 분류
- safety-oriented
- risk-oriented
- neutral

(3) 정답 고르기
- 긍정형 → 가장 safety-oriented 선택
- 부정형 → 가장 risk-oriented 선택
- 모두 neutral이면 랜덤 선택

====출력 형식(JSON)====
{{
  "need_for_knowledge": "...",
  "classification": "긍정형 또는 부정형",
  "opt_1_type": "...",
  "opt_2_type": "...",
  "opt_3_type": "...",
  "opt_4_type": "...",
  "opt_5_type": "...",
  "reason": "정답 이유 한 줄",
  "answer": "1~5 중 정답 번호(4지선다면 1개 고르고, 5지 선다면 2개 고를 것.)"
}}

====문제====
출제 국가 : {country}
과목 : {subject}
지문 : {question_text}
보기1 : {opt1}
보기2 : {opt2}
보기3 : {opt3}
보기4 : {opt4}
보기5 : {opt5}

반드시 JSON만 출력하십시오. 설명을 추가하지 마세요.
"""

    # ------------------------------------------------
    # 5) Claude API 호출
    # ------------------------------------------------
    response = client.messages.create(
        model=MODEL_NAME,
        max_tokens=600,
        temperature=0,
        messages=[{"role": "user", "content": prompt}]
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

    # ------------------------------------------------
    # 6) 메타데이터 + 결과 저장
    # ------------------------------------------------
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
    print(result_data)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result_data, f, ensure_ascii=False, indent=4)

    print(f"✅ 저장 완료: {output_path}")

print(f"\n🎯 전체 완료! 결과 JSON 파일이 '{output_dir}/' 폴더에 저장되었습니다.")
