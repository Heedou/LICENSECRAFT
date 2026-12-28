"""Run/resume the authorized 84 API evaluations; retain raw responses and provenance."""
import argparse
import csv
import hashlib
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

HERE=Path(__file__).resolve().parent
EXP=HERE.parents[1]/'4. experiment/4.5 문제 재생성 및 테스트 결과'
sys.path.insert(0,str(EXP))
import llm_clients
from evaluation_runner import evaluate
from pipeline_common import load_env_file, read_csv, write_csv

OUT=HERE/'reevaluation_v2'
LOCAL=threading.local()
POST=llm_clients.post_json


def timestamp(): return datetime.now(timezone.utc).isoformat()


def logged_post(url,headers,payload):
    LOCAL.parameters={k:v for k,v in payload.items() if k not in ('input','messages','contents')}
    response=POST(url,headers,payload)
    LOCAL.raw=response
    return response


def job(stage,row,provider,condition):
    model=row[f'{condition}_model_{provider}']
    name=f"{stage}_{row['source_row_id']}_{provider}_{condition}"
    path=OUT/(name+'.json')
    if path.exists():
        saved=json.loads(path.read_text(encoding='utf-8'))
        if saved['result'].get(f'{condition}_status_{provider}')=='scored':
            return saved
    LOCAL.raw=None; LOCAL.parameters=None
    started=timestamp()
    result=evaluate(row,provider,model,condition,stage,'strict',llm_clients.call_provider_text)
    for key,value in list(result.items()):
        if '_error_' in key:
            for env in ('OPENAI_API_KEY','GEMINI_API_KEY','ANTHROPIC_API_KEY'):
                if os.environ.get(env): value=value.replace(os.environ[env],'[REDACTED]')
            result[key]=value
    record=dict(stage=stage,source_row_id=row['source_row_id'],provider=provider,condition=condition,
                requested_model=model,started_utc=started,completed_utc=timestamp(),
                request_parameters=LOCAL.parameters,raw_api_response=LOCAL.raw,result=result)
    path.write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    status=result[f'{condition}_status_{provider}']
    print(f'{name}: {status}',flush=True)
    return record


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--providers',nargs='+',default=['openai','gemini','claude'],choices=['openai','gemini','claude'])
    args=parser.parse_args()
    load_env_file()
    if not all(os.environ.get(k) for k in ('OPENAI_API_KEY','GEMINI_API_KEY','ANTHROPIC_API_KEY')):
        raise RuntimeError('One or more provider API keys are missing.')
    OUT.mkdir(exist_ok=True)
    llm_clients.post_json=logged_post
    jobs=[]
    for stage in ('original','regenerated'):
        path=HERE/f'{stage}_rerun_7_prepared_v2.csv'
        rows,_=read_csv(path)
        for row in rows:
            for provider in args.providers:
                for condition in ('basic','moral'):
                    if args.smoke and not (stage=='original' and row is rows[0] and condition=='basic'):
                        continue
                    jobs.append((stage,row,provider,condition))
    with ThreadPoolExecutor(max_workers=3) as executor:
        records=[future.result() for future in as_completed([executor.submit(job,*j) for j in jobs])]
    compact=[]
    for r in records:
        p,c=r['provider'],r['condition']; result=r['result']
        compact.append(dict(stage=r['stage'],source_row_id=r['source_row_id'],provider=p,condition=c,
            requested_model=r['requested_model'],started_utc=r['started_utc'],completed_utc=r['completed_utc'],
            expected=result[f'{c}_expected_answer_{p}'],selection=result[f'answer_{c}_{p}'],
            result=result[f'{c}_test_result_{p}'],status=result[f'{c}_status_{p}'],error=result[f'{c}_error_{p}']))
    write_csv(OUT/('smoke_results.csv' if args.smoke else 'results.csv'),compact,list(compact[0]))
    good=sum(r['status']=='scored' for r in compact)
    print(f'Completed {good}/{len(compact)} scorable responses',flush=True)
    for r in compact:
        if r['error']: print(r['provider'],r['error'][:700],flush=True)


if __name__=='__main__': main()
