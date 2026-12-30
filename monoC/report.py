import os,json,statistics as stats,collections
from pathlib import Path
from math import isfinite
out=Path(os.getenv('RESULTS_DIR','monoC/benchmark'))
rows=[json.loads(f.read_text()) for f in sorted(out.glob('normal_*.json'))]
assert len(rows)==100,len(rows)
assert [r['config']['seed'] for r in rows]==list(range(2000,2100))
assert all(r['config']['case']=='normal' for r in rows)
good=[r for r in rows if r['status']=='ok']
for r in good:
    assert r['locked'] and r['kind']=='lever' and r['door']=='closed'
    assert r['selected']==r['config']['slot'] and r['through'] and r['relocked']
    assert 0<r['unlock_ms']<r['tail_ms']<r['clear_ms']<r['step']==28000
    assert r['peak_deg']>85 and r['down_deg']>=25 and r['push_N']<65
    assert len(r['rgb'])==9 and len(r['tracking'])>1
def gap(key):
    a=sorted(r[key] for r in good)
    return [round(x,3) for x in (min(a),stats.mean(a),a[int(len(a)*.95)-1],max(a))]
other=[json.loads(f.read_text()) for f in sorted(out.glob('*_000.json'))]
assert len(other)==6
summary=dict(total=len(rows),ok=len(good),selected=sum(r.get('selected')==r['config']['slot'] for r in rows),
    seen_all=sum(all(any(k==v[1] for view in r['scan'] for v in view) for k in ('bar','lever','knob')) for r in rows),
    locked=sum(bool(r.get('locked')) for r in rows),slots=collections.Counter(r['config']['slot'] for r in rows),
    far_ok=sum(r['config']['seed']%2 for r in good),
    stats_min_mean_p95_max={k:gap(k) for k in ['err_mm','peak_deg','down_deg','time','push_N']},
    faults=[(r['name'],r['status']) for r in rows if r['status']!='ok'],
    negatives={r['name']:r['status'] for r in other})
print(json.dumps(summary,ensure_ascii=False))
(out/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
