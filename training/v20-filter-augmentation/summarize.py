import csv,json,statistics as st
from pathlib import Path
root=Path(__file__).resolve().parent/'runs_v20';rows=[]
for p in sorted(root.glob('*/summary.json')):
 d=json.loads(p.read_text());rows.append({k:d[k] for k in ('arm','seed','best_epoch','best_score','filter_probability','actual_filter_fraction')}|d['best'])
if not rows:raise SystemExit('No results')
with (root/'per_run.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
for arm in 'abcd':
 r=[x for x in rows if x['arm']==arm];print(arm,'N=',len(r))
 for k in ('actual_filter_fraction','best_score','synthetic_S_f1','synthetic_D_f1','real_dev_S_f1','real_dev_D_f1','ppgbp_S_ref_hits','ppgbp_S_mae_ms','synthetic_noise_S_fp_per_min'):
  a=[x[k] for x in r if x[k] is not None];print(' ',k,round(st.mean(a),5) if a else None,'SD',round(st.stdev(a),5) if len(a)>1 else None)
