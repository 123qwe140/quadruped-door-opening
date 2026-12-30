from door_run import DoorRun
import concurrent.futures,json,csv
from pathlib import Path
from collections import OrderedDict
OUT=Path('results/passage')
OUT.mkdir(exist_ok=True, parents=True)
def run(k):
 r=DoorRun()
 r.m.jnt_stiffness[r.m.joint('hinge').id]=k
 with (OUT/f'push_k{k}.csv').open('w',newline='',encoding='utf-8-sig') as f:
    r.wait=0
    writer=csv.DictWriter(f,fieldnames=list(r.data()))
    writer.writeheader()
    while not r.p.done:
        r.advance(20)
        writer.writerow(r.data())
        if r.p.count==7800:
            r.handle('pause')
            before=r.d.qpos.copy()
            r.advance(300)
            assert (before==r.d.qpos).all()
            r.handle('play')
 return dict(stiffness_Nm_rad=k,**r.data(),unlock_ms=r.unlock_time,dual_at_unlock=r.both_at_unlock,max_grip_gap_ms=r.worst_gap,
        rear_exit_ms=r.passed_at,release_ms=r.release_at,sweep_clear_ms=r.exit_at,min_ground_wheels=r.min_support,peak_tilt_deg=r.maxTilt)
if __name__=='__main__':
 with concurrent.futures.ProcessPoolExecutor(4) as pool: result=list(pool.map(run,[12,10,14,16]))
 for s in result: print(s['stiffness_Nm_rad'],s['note'],s['t'],s['peakPush'],s['peak'],s['min_ground_wheels'],s['dual_at_unlock'])
 print(result[0])
 (OUT/'summary.json').write_text(json.dumps(result,indent=2,ensure_ascii=False))
 r=DoorRun()
 r.limit=5.
 r.advance(30000)
 print('fault',r.p.failure,r.p.count)
 assert r.p.failure and not r.p.unlocked
 r.reset()
 r.m.jnt_stiffness[r.m.joint('handle').id]=160
 r.advance(30000)
 print('jam',r.p.failure,r.p.count)
 assert r.p.failure and not r.p.unlocked
 import mujoco as mj
 cam=mj.MjvCamera()
 opt=mj.MjvOption()
 opt.geomgroup[3]=0
 r=DoorRun()
 r.wait=0
 from PIL import Image
 with mj.Renderer(r.m,height=540,width=960,max_geom=2500) as renderer:
    for t in (0,5400,8100,9900,13700,18400,21700,23900,28000):
        r.advance(t-r.p.count)
        r.camera('auto',cam,opt)
        renderer.update_scene(r.d,camera=cam,scene_option=opt)
        pixels=renderer.render()
        Image.fromarray(pixels).save(OUT/f'step_{t}.jpg',quality=86)
        print(t,r.p.stage,round(pixels.mean(),2))
 assert r.p.success
 assert all(q['mode']=='success' and q['min_ground_wheels']==4 and q['dual_at_unlock'] and q['rear_exit_ms'] < q['release_ms'] for q in result)
