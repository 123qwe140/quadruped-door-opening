import json,numpy as np,sys,collections,os
from pathlib import Path
out=Path(os.getenv('RESULTS_DIR','monoY/final'))
def read(kind):
    return [json.loads(f.read_text()) for f in sorted(out.glob(kind+'_*.json'))]
def stats(values):
    a=np.array(values,dtype=float)
    if len(a)==0:return None
    return np.round([np.mean(a),np.median(a),np.percentile(a,95),np.max(a)],4).tolist()
rows=read('normal')
assert len(rows)==100
good=[r for r in rows if r['status']=='ok']
for r in good:
    assert r['through'] and r['relocked'] and r['locked'] and r['step']==28000
    assert 0<r['unlock_ms']<r['tail_ms']<r['clear_ms']<r['step']
    assert r['down_deg']>=25 and r['peak_deg']>85 and len(r['servo'])>=3
    assert r['selected']==r['config']['slot']
def frame_error(r):
    o=r['config']
    return np.linalg.norm(np.array(r['offset'][:2])-o['shift']-[0.,1.55*o['slot']])*1000
def count(kind):return sum(r.get('status')=='ok' for r in read(kind))
on,off=read('bias_on'),read('bias_off')
assert len(on)==len(off)==10
paired=[]
for a,b in zip(on,off):
    assert a['config']['seed']==b['config']['seed']
    if 'after_mm' in a and 'after_mm' in b:paired.append([a['after_mm'],b['after_mm']])
summary=dict(total=len(rows),passed=len(good),far=sum(r['config']['seed']%2 for r in good),
 selected=sum(r.get('selected')==r['config']['slot'] for r in rows),
 locked=sum(bool(r.get('locked')) for r in rows),
 faults=[(r['name'],r['status']) for r in rows if r['status']!='ok'],
 frame_mm=stats([frame_error(r) for r in good]),
 metrics={k:stats([r[k] for r in good]) for k in ['initial_mm','after_mm','peak_deg','down_deg','time','push_N']},
 servo_updates=stats([len(r['servo']) for r in good]),
 servo_nonzero=sum(any(q[-2] or q[-1] for q in r['servo']) for r in good),
 bias_pairs=len(paired),biased_on_mm=stats([a for a,b in paired]),biased_off_mm=stats([b for a,b in paired]),
 paired_on_pass=count('bias_on'),paired_off_pass=count('bias_off'),
 negatives={k:read(k)[0]['status'] for k in ('blind','absent','lost_enroute','loss','servo_loss','before_grasp','during_push')})
(out/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
print(json.dumps(summary,ensure_ascii=False))
