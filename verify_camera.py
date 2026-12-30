import os
os.environ.update(MUJOCO_GL='egl',OPENBLAS_NUM_THREADS='1')
from vision_door import *
from camera_fixture import options
import json
from pathlib import Path
OUT=Path('results/vision32')
def trial(case):
    kind,index=case
    r=CameraDoor(kind if kind in ('knob','bar','none') else 'lever',index)
    if kind=='black':r.filter=lambda rgb:np.zeros_like(rgb)
    if kind=='shift':r.filter=lambda rgb:np.roll(rgb,-16,axis=1)
    with mj.Renderer(r.m,height=720,width=960,max_geom=2500) as v:
        r.source=v
        truth=r.d.site('grasp').xpos.copy()
        if kind in ('bar','knob'):truth=r.d.geom('grip').xpos.copy()
        r.wait=0
        r.advance(3501)
        eye=r.vision
        delta=(eye.position-truth)*1000 if eye.position is not None else None
        if kind in ('bar','knob') and eye.approx is not None:delta=(eye.approx[0]-truth)*1000
        print(kind,index,'true',truth.round(3),'pred',r.data()['xyz'],'delta_mm',None if delta is None else delta.round(3),'frames',len(eye.samples),'rms',r.data()['rms'],'angle',r.data()['pitch'],eye.kind,eye.state,np.round(eye.doors,3),r.p.failure,flush=True)
        r.advance(26000)
        row=r.data()
        row.update(case=kind,truth_mm=(truth*1000).round(3).tolist(),error_mm=None if delta is None else round(float(np.linalg.norm(delta)),3),unlock_ms=r.unlock_time,tail_ms=r.passed_at,release_ms=r.release_at,
            supports=r.min_support,lock_ms=r.lock_time)
        print(kind,index,row['note'],r.p.count,row['peak'],row['peakPush'],flush=True)
        return row
if __name__=='__main__':
    import concurrent.futures
    with concurrent.futures.ProcessPoolExecutor(3) as pool:
        rows=list(pool.map(trial,[('lever',i) for i in range(4)]+[(k,0) for k in ('none','black','knob','bar','shift')]))
    (OUT/'runs.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False))

