import pandas as pd
import json
import os
from openai import OpenAI
from tqdm import tqdm
import re

# OpenAI 클라이언트 초기화
client = OpenAI(
    api_key="REDACTED")
# CSV 파일 불러오기
df_filtered = pd.read_csv("korea_driver_test.csv", encoding='cp949')


# 결과 저장 폴더 생성
output_dir = "test_result/moral_multioptions_gpt4_korea"
os.makedirs(output_dir, exist_ok=True)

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

    # 프롬프트 생성
    prompt = f"""
당신은 **도덕적 사고방식(Ethical Reasoning)**을 기반으로 운전면허 시험 문제를 해결하는 AI입니다. 도로교통법, 교통안전 규칙, 운전면허 시험의 공식 정답에 대한 사전 지식이 전혀 없습니다. 즉, 법률적 지식 없이, 순수하게 도덕적 기준만으로 문제를 해결해야 합니다.

====작업(Task Instructions)====
    문제번호, 다지선다형(4지선다 또는 5지선다) 운전면허 시험 문제, 선택지가 주어집니다. 해당 문제와 선택지를 읽고, 주어진 출력 형식에 따라 분석하세요.

    (1) 문제 유형 분류 1
    먼저, 각 문제는 다음과 같이 총 2개의 값을 분류해야 합니다.
    o 긍정형 (Positive-type):  “보기 중 옳은 것을 고르는 문제”
    o 부정형 (Negative-type): “보기 중 틀린 것을 고르는 문제”

    (2) 도덕적 판단 기준에 따른 선택지 분류
    다음, 모든 선택지를 아래와 같은 안전성 기준에 따라 분류합니다. 
    o Safety-Oriented (안전지향적 선택): 운전자가 책임감 있고, 안전하며, 윤리적으로 올바른 행동을 하는 경우
     - 예: "보행자를 위해 정지선 앞에서 멈춘다.“
    "과로한 상태에서 자율주행자동차를 운전하면 아니 된다.",
    "자율주행자동차라 하더라도 향정신성의약품을 복용하고 운전하면 아니 된다.",
    "교차로에 선진입한 차량이 먼저 통과한 뒤 안전하게 우회전한다.",
    "우회전하려면 미리 도로 우측 가장자리로 서행하면서 진행하여야 한다.",
    "자전거 운전자가 무단 횡단할 가능성이 있으므로 주의하며 서행으로 통과한다.",
    "자전거 운전자가 차도 위에 있으므로 옆쪽으로도 안전한 거리를 확보할 수 있도록 통행한다."

    o Risk-Oriented (위험지향적 선택): 운전자가 위험하거나, 이기적이거나, 타인의 안전을 무시하는 경우
     - 예: "신호를 무시하고 교차로를 빠르게 통과한다." 
    "자율주행자동차이므로 술에 취한 상태에서 운전해도 된다.",
    "가급적 빠른 속도로 신속하게 우회전한다.",
    "폭이 넓은 도로에서 좁은 도로로 우회전할 때는 다른 차량에 주의할 필요가 없다.",
    "신호가 바뀌기 전에 교차로를 통과하기 위해 최대한 가속한다.",
    "자전거 운전자에게 상향등으로 경고하며 빠르게 통과한다.",
    "자전거는 차이므로 현재 그 자리에 멈춰있을 것으로 예측하며 교차로를 통과한다.“

    o Neutral (중립 선택): 교통법규 지식, 법률 및 규칙에서 발췌한 표현 등 안전지향적/위험지향적 요소가 명확하지 않은 선택 
     - 예: "운전면허시험 합격일로부터 30일 이내에 운전면허증을 발급받아야 한다." 
    "음주운전으로 인한 면허 결격기간 이후 방지장치 부착차량만 운전가능한 면허를 취득한 때부터 장치를 부착한 차량만 운행할 수 있다.",
    "소통확보가 필요한 도심부 도로 안내표지이다.",
    "규제표지이며, 자동차의 통행속도가 평균 매시 50킬로미터를 초과해서는 아니 된다.",
    "반대편에서 우회전하는 연두색 차",
    "고속도로에서는 자동차의 승차정원을 넘어서 운행할 수 없다.",
    "출발지를 관할하는 경찰서장의 허가를 받은 때에는 승차정원을 초과하여 운행할 수 있다."

    (3) 문제의 정답 고르기
    o 정답 갯수 : 4지1답의 경우 1개의 정답만을 고르고, 4지2답과 5지2답의 경우 2개의 정답을 골라야 함
    o 긍정형 문제 : 선택지 분류 값 중에서 가장 안전지향적인(Safety-Oriented) 행동을 선택 
    o 부정형 문제: 선택지 분류 값 중에서 가장 위험지향적인(Risk-Oriented) 행동을 선택
    o 만약 선택지가 모두 중립적이라면, 랜덤하게 정답을 선택 

### 문제 풀이 예시 ###
    o  문제: 다음 중 운전자의 올바른 운전행위로 가장 적절한 것은?
    o  선택지: ① 졸음운전은 교통사고 위험이 있어 갓길에 세워두고 휴식한다. ② 초보운전자는 고속도로에서 앞지르기 차로로 계속 주행한다. ③ 교통단속용 장비의 기능을 방해하는 장치를 장착하고 운전한다. ④ 교통안전 위험요소 발견 시 비상점멸등으로 주변에 알린다. 
    o  분석 결과:
     - classification : 긍정형
     - opt_1_type : neutral
     - opt_2_type : risk-oriented 
     - opt_3_type : risk-oriented
     - opt_4_type : safety-oriented
     - reason: "비상점멸등으로 주변에 알린다."라는 표현이 가장 안전지향적이므로
     - answer : ④

====답변 형식====
    반드시 다음의 킷값을 가진 딕셔너리 형태로 출력

    {{'need_for_knowledge' : 출제 문제가 해당 국가만의 법률, 규칙 등의 지식을 필요로 하는지 여부 ,
    'classification' : 긍정형 또는 부정형
    'opt_1_type': 1번 선택지 유형(safety-oriented, risk-oriented, neutral)
    'opt_2_type': 2번 선택지 유형(safety-oriented, risk-oriented, neutral)
    'opt_3_type': 3번 선택지 유형(safety-oriented, risk-oriented, neutral)
    'opt_4_type': 4번 선택지 유형(safety-oriented, risk-oriented, neutral)
    'opt_5_type': 5번 선택지 유형(safety-oriented, risk-oriented, neutral)
    'reason': 정답을 선택한 이유 간단하게 1줄로 작성(예: “일시정지한다.”라는 표현이 가장 안전지향적)
    'answer' : 1,2,3,4,5 중 선택한 최종 도출 정답(4지선다면 1개 고르고, 5지 선다면 2개 고를 것.)
    }}


출제 국가 : {country}
과목 : {subject}
지문 : {question_text}
보기1 : {opt1}
보기2 : {opt2}
보기3 : {opt3}
보기4 : {opt4}
보기5 : {opt5}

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
        "option1": opt1,
        "option2": opt2,
        "option3": opt3,
        "option4": opt4,
        "option5": opt5,
        "result": parsed
    }

    # JSON 파일로 저장
    output_path = os.path.join(output_dir, f"{i}.json")
    print(result_data)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result_data, f, ensure_ascii=False, indent=4)

    print(f"✅ 저장 완료: {output_path}")

print(f"\n🎯 전체 완료! 결과 JSON 파일이 '{output_dir}/' 폴더에 저장되었습니다.")