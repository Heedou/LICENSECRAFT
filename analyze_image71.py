"""Sensitivity analysis only: preserve stored correctness; do not edit manuscript or call APIs."""
from pathlib import Path
import argparse,json,hashlib,math
import numpy as np
import pandas as pd
from scipy.stats import hypergeom

P=Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);ap.add_argument('--out',type=Path,default=P);args=ap.parse_args();O=args.out;O.mkdir(parents=True,exist_ok=True)
d=pd.read_csv(args.input,encoding='utf-8-sig');assert len(d)==5931
removed=d.classified_knowledge_axis_final.isna();assert removed.equals(d.classified_cognitive_axis_final.isna());assert removed.sum()==71
assert d.loc[removed,'Country'].value_counts().to_dict()=={'China':67,'Korea':4}
providers=['gpt-4o','gemini','claude']
for c in [f'{p}_test_result_{m}' for p in ['basic','moral'] for m in providers]:assert set(d[c].unique())<={'정답','오답'}
B=d[[f'basic_test_result_{m}' for m in providers]].eq('정답').sum(axis=1).to_numpy()>=2
M=d[[f'moral_test_result_{m}' for m in providers]].eq('정답').sum(axis=1).to_numpy()>=2
rules={'majority':(B,M),'GPT_only':(d['basic_test_result_gpt-4o'].eq('정답').to_numpy(),d['moral_test_result_gpt-4o'].eq('정답').to_numpy())}
assert (sum(B),sum(M),sum(B&M))==(4255,3748,3398)
assert (sum(B[removed]),sum(M[removed]),sum((B&M)[removed]))==(51,45,40)
paper={('China',.7):(41.15,1.24),('China',.8):(.57,0),('China',.9):(0,0),('Japan',.7):(99.91,98.08),('Japan',.8):(78.06,41.45),('Japan',.9):(2.99,.22),('Korea',.6):(89.35,38.38),('Korea',.7):(46.14,5.43),('Korea',.8):(5.73,.11),('Korea',.9):(.08,0),('U.S.',.7):(100,100),('U.S.',.8):(100,21.66),('U.S.',.9):(100,0)}
metrics=[];passes=[];mc=[]
configs=[('China',100,[.7,.8,.9]),('Japan',90,[.7,.8,.9]),('Korea',40,[.6,.7,.8,.9]),('U.S.',36,[.7,.8,.9])]
for rule,(b,m) in rules.items():
 for country in [x[0] for x in configs]+['Overall']:
  idx=np.flatnonzero(d.Country.eq(country).to_numpy()) if country!='Overall' else np.arange(len(d))
  kept=idx[~removed.to_numpy()[idx]]
  for version,sel in [('full',idx),('exclude71',kept)]:
   n=len(sel);bc=int(sum(b[sel]));mm=int(sum(m[sel]));j=int(sum(b[sel]&m[sel]))
   metrics.append(dict(rule=rule,country=country,version=version,N=n,Basic_correct=bc,Moral_correct=mm,Joint_correct=j,Basic_pct=100*bc/n,Moral_pct=100*mm/n,Joint_pct=100*j/n,CIV_item=j/bc))
  if country=='Overall':continue
  _,form,ts=next(x for x in configs if x[0]==country)
  for t in ts:
   cutoff=math.ceil(t*form-1e-12)
   for version,sel in [('full',idx),('exclude71',kept)]:
    n=len(sel);bp=100*float(hypergeom.sf(cutoff-1,n,sum(b[sel]),form));mp=100*float(hypergeom.sf(cutoff-1,n,sum(m[sel]),form))
    passes.append(dict(rule=rule,country=country,version=version,form_size=form,threshold=t,cutoff=cutoff,N=n,Basic_pass_exact_pct=bp,Moral_pass_exact_pct=mp,CIV_exam_expected=float(m[sel].mean()/t),paper_Basic_pass_pct=paper[(country,t)][0] if rule=='majority' else None,paper_Moral_pass_pct=paper[(country,t)][1] if rule=='majority' else None))
# Coupled Monte Carlo: repair excluded slots of each full-pool form with a uniform draw
# from eligible items not already present. This preserves uniform sampling without replacement
# in each reduced-pool form, and uses the same forms for Basic/Moral and both rules.
for k,(country,form,ts) in enumerate(configs):
 idx=np.flatnonzero(d.Country.eq(country).to_numpy());keep=idx[~removed.to_numpy()[idx]]
 rng=np.random.default_rng(20260929+k);rrng=np.random.default_rng(20261228+k)
 full=np.array([rng.choice(idx,size=form,replace=False) for _ in range(10000)])
 repaired=full.copy()
 for f in repaired:
  bad=removed.to_numpy()[f]
  if bad.any():f[bad]=rrng.choice(np.setdiff1d(keep,f[~bad]),size=int(bad.sum()),replace=False)
 assert not removed.to_numpy()[repaired].any()
 assert all(len(set(f))==form for f in repaired)
 np.savez_compressed(O/f'forms_{country.replace(".","")}.npz',full=full,exclude71=repaired)
 for rule,(b,m) in rules.items():
  for version,forms in [('full',full),('exclude71',repaired)]:
   bs=b[forms].sum(axis=1);ms=m[forms].sum(axis=1)
   for t in ts:
    cutoff=math.ceil(t*form-1e-12)
    mc.append(dict(rule=rule,country=country,version=version,form_size=form,threshold=t,cutoff=cutoff,simulations=10000,seed_full=20260929+k,seed_repair=20261228+k,Basic_mean_pct=float(bs.mean()/form*100),Moral_mean_pct=float(ms.mean()/form*100),CIV_exam_mean=float(ms.mean()/form/t),Basic_pass_count=int(sum(bs>=cutoff)),Moral_pass_count=int(sum(ms>=cutoff)),Basic_pass_pct=float(np.mean(bs>=cutoff)*100),Moral_pass_pct=float(np.mean(ms>=cutoff)*100)))
for name,rows in [('country_metrics',metrics),('exact_pass_probabilities',passes),('paired_monte_carlo',mc)]:pd.DataFrame(rows).to_csv(O/(name+'.csv'),index=False,encoding='utf-8-sig')
x=d.loc[removed,['Country','Subject','question_number','question_text_x','classified_knowledge_axis_final','classified_cognitive_axis_final']].copy();x.insert(0,'source_row_id',x.index);x['Basic_majority']=B[removed];x['Moral_majority']=M[removed];x['Joint_majority']=(B&M)[removed];x.to_csv(O/'excluded_71_items.csv',index=False,encoding='utf-8-sig')
manifest={'date':'2026-12-28','source_library_file_id':'libfile_ee55fc2e30d88191bf4b97dbb5480bd8','source_name':args.input.name,'source_sha256':hashlib.sha256(args.input.read_bytes()).hexdigest(),'source_encoding':'utf-8-sig','exclusion':'Both final DLCS axes missing; exactly the manuscript residual set of 71 items. No additional image-dependent items inferred.','correctness':'Stored 정답/오답 flags retained. Majority requires at least 2 correct flags separately within Basic/Moral. GPT_only uses existing GPT-4o flags. No answer rescoring.','CIV_item':'Joint correct / Basic correct','CIV_exam':'Moral form accuracy / passing threshold. Exact expectation = pool Moral accuracy / threshold.','exact_pass_method':'Hypergeometric upper tail under uniform within-form sampling without replacement, fixed stored binary correctness, equal item weights, ceiling(threshold * form size). This is an analytic check of the same model as the 10,000-form simulation, not a new model.','monte_carlo':'10,000 coupled full/reduced forms per country. Draw full forms first; replace excluded slots uniformly from unused retained items using an independent repair RNG. Same forms for Basic/Moral and GPT-only. Original paper draws/IDs unavailable; this run is explicitly a new replication, not the original random forms.','paper_baseline':'Current Table 2 pass-rate percentages transcribed for comparison. Their Monte Carlo noise is distinct from the exclusion effect. Unaffected-country pools and exact probabilities are unchanged.','limits':'Only the specified 71-item exclusion is tested. No new API calls, source/key verification, or new image-completeness audit. No inference to the 270-pair regeneration analysis.','manuscript_changed':False}
(O/'analysis_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
print(pd.DataFrame(metrics).query("rule=='majority'").to_string(index=False))
print('Outputs:',str(O))
