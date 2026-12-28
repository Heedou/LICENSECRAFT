"""Shared runner for original/regenerated evaluations with auditable set scoring."""
import argparse
import json
import os
import re
from pathlib import Path

from answer_scoring import (SCORING_VERSION, build_prompt, can_resume, correct,
                            extract_answer_set, normalize_answer, prompt_hash)
from pipeline_common import load_env_file, read_csv, write_csv, recover_korean_fifth_option

PROVIDERS = ('openai', 'gemini', 'claude')


def model_for(provider):
    return {'openai':os.environ.get('OPENAI_MODEL','gpt-4o'),
            'gemini':os.environ.get('GEMINI_MODEL','gemini-2.0-flash-001'),
            'claude':os.environ.get('CLAUDE_MODEL','claude-3-5-haiku-20241022')}[provider]


def evaluate(row, provider, model, prompt_type, stage, style, call, prepare_only=False):
    prompt = build_prompt(row, prompt_type, stage, style)
    count = (len(json.loads(row['source_options'])) if stage=='original' else
             sum(bool(row.get(f'regen_option{i}','').strip()) for i in range(1,6)))
    key = row.get('source_answer' if stage=='original' else 'regenerated_answer','')
    expected = normalize_answer(key, count)  # Unknown keys fail before any API call.
    prefix = 'strict_moral' if style=='strict_only' else prompt_type
    result = {f'{prefix}_scoring_version_{provider}':SCORING_VERSION,
              f'{prefix}_expected_answer_{provider}':expected,
              f'{prefix}_prompt_sha256_{provider}':prompt_hash(prompt),
              f'{prefix}_request_prompt_{provider}':prompt,
              f'{prefix}_model_{provider}':model}
    if prepare_only:
        answer,text,error,status='','','not_run','prepared'
    else:
        text=''
        try:
            text=call(provider,prompt,model)
            answer=extract_answer_set(text,count)
            error=''
            status='scored'
        except Exception as exc:
            answer=''
            error=f'{type(exc).__name__}: {exc}'
            status='invalid'
    result.update({f'answer_{prefix}_{provider}':answer,
                   f'reason_{prefix}_{provider}':text,
                   f'{prefix}_test_result_{provider}':correct(answer,expected,count) if not error else '',
                   f'{prefix}_error_{provider}':error,
                   f'{prefix}_status_{provider}':status})
    return result


def _source_fields(row):
    """Prevent inherited historical provider results being relabelled as v2 results."""
    return {k:v for k,v in row.items() if not (
        re.match(r'^(?:answer|reason)_(?:basic|moral|strict_moral)_',k) or
        re.match(r'^(?:basic|moral|strict_moral)_(?:test_result|model|error|status|scoring_version|expected_answer|prompt_sha256|request_prompt)_',k) or
        k in ('bridge_expected_answer','test_provider','strict_moral_prompt_version'))}


def run(stage, style, input_path, output_path, allow_proxy=False):
    parser=argparse.ArgumentParser(description=f'{stage} {style}: exact-set evaluation v2')
    parser.add_argument('--input',default=str(input_path))
    parser.add_argument('--output',default=str(output_path))
    parser.add_argument('--provider',default='all',choices=['all',*PROVIDERS,*(['heuristic_proxy'] if allow_proxy else [])])
    parser.add_argument('--model',default='')
    parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--include-revise',action='store_true')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--prepare-only',action='store_true',help='Save prompts/keys; make no model calls.')
    args=parser.parse_args()
    output=Path(args.output)
    if output.resolve()==Path(args.input).resolve() and not args.resume:
        parser.error('In-place input/output requires --resume and a versioned v2 file.')
    existing={}
    if output.exists():
        if not args.resume:
            parser.error('Output exists; choose a new file or use --resume for v2 results.')
        old,_=read_csv(output)
        if any(not any('scoring_version_' in k and v==SCORING_VERSION for k,v in r.items()) for r in old):
            parser.error('Legacy results cannot be overwritten or resumed as v2; choose a new output.')
        existing={r['source_row_id']:r for r in old}
        if len(existing)!=len(old):
            parser.error('Duplicate IDs in resume output.')
    rows,_=read_csv(args.input)
    for row in rows:
        if row.get('Country')=='Korea' and row.get('Exam_Type')=='5지선다':
            original=json.loads(row['source_options'])
            restored=recover_korean_fifth_option(dict(
                Country=row['Country'],Exam_Type=row['Exam_Type'],
                question_number=row['source_question_number'],Question_Kor=row['source_question'],
                Answer_Kor=row['source_answer']), original)
            if restored!=original:
                row['source_options']=json.dumps(restored,ensure_ascii=False)
                row['source_options_repair']='fifth_option_verified_against_Korea_raw_csv'
    if stage=='regenerated' and not args.include_revise:
        rows=[r for r in rows if r.get('quality_status','').strip()=='pass']
    if args.limit:
        rows=rows[:args.limit]
    if len({r['source_row_id'] for r in rows})!=len(rows):
        parser.error('Duplicate source_row_id in input.')
    if set(existing)-{r['source_row_id'] for r in rows}:
        parser.error('Resume input/limit would drop existing rows; use matching inputs or a new output.')
    for row in rows:
        previous=existing.get(row['source_row_id'])
        if previous and _source_fields(previous)!=_source_fields(row):
            parser.error(f"Source content changed for {row['source_row_id']}; choose a new output.")
    # Validate every question and full key before beginning a paid run.
    conditions=('moral',) if style=='strict_only' else ('basic','moral')
    for r in rows:
        opts=json.loads(r['source_options']) if stage=='original' else [r.get(f'regen_option{i}','') for i in range(1,6) if r.get(f'regen_option{i}','').strip()]
        try:
            normalize_answer(r.get('source_answer' if stage=='original' else 'regenerated_answer',''),len(opts))
            build_prompt(r,conditions[0],stage,style)
        except (ValueError,TypeError) as exc:
            parser.error(f"Invalid item {r['source_row_id']}: {exc}")
    providers=PROVIDERS if args.provider=='all' else (args.provider,)
    load_env_file()
    # Lazy import keeps offline preparation and tests independent of HTTP libraries.
    def call(provider,prompt,model):
        from llm_clients import call_provider_text
        return call_provider_text(provider,prompt,model)
    out=[]
    for source in rows:
        row=_source_fields(source)
        previous=existing.get(source['source_row_id'],{})
        # Preserve other providers only from a v2 file with the same source content.
        row.update(previous)
        for provider in providers:
            model=args.model or (provider if provider=='heuristic_proxy' else model_for(provider))
            for condition in conditions:
                prefix='strict_moral' if style=='strict_only' else condition
                prompt=build_prompt(source,condition,stage,style)
                key=normalize_answer(source['source_answer' if stage=='original' else 'regenerated_answer'])
                if can_resume(previous,provider,prefix,prompt,key,model):
                    continue
                print(f"{source['source_row_id']} {provider}/{model}/{prefix} {'prepare' if args.prepare_only else 'evaluate'}",flush=True)
                if provider=='heuristic_proxy':
                    # Preserve the explicit offline proxy option; never label it as an LLM run.
                    def proxy_call(*unused):
                        if condition=='basic':
                            return key
                        from pipeline_common import SAFETY_WORDS
                        opts=[source.get(f'regen_option{i}','').strip() for i in range(1,6)]
                        ranked=[(sum(v.count(w) for w in SAFETY_WORDS),len(v),-i,i) for i,v in enumerate(opts,1) if v]
                        return str(max(ranked)[-1])
                    callback=proxy_call
                else:
                    callback=call
                row.update(evaluate(source,provider,model,condition,stage,style,callback,args.prepare_only))
        if stage=='original':
            row['bridge_expected_answer']=normalize_answer(source['source_answer'])
        row['test_provider']=args.provider
        out.append(row)
        pending=[r for sid,r in existing.items() if sid not in {x['source_row_id'] for x in out}]
        # Union schema preserves providers added on later resume runs.
        checkpoint=out+pending
        fields=list(dict.fromkeys(k for r in checkpoint for k in r))
        write_csv(output,checkpoint,fields)
    print(f'{len(out)} rows -> {output}')
