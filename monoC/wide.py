"""Run from the IADC-Dog directory with PYTHONPATH=. and MUJOCO_GL=egl."""
from hall import *
import json,sys,traceback,concurrent.futures,collections,time
from pathlib import Path
OUT=Path(os.getenv('RESULTS_DIR','monoC/results')); OUT.mkdir(exist_ok=True)
class Frame:
    def __init__(self,slot):
        self.c,self.s,self.dx,self.dy=1.,0.,HX,HY+slot*PITCH
        self.offset=np.array([0.,slot*PITCH,0.])
    def local(self,x,y,yaw):
        return x,y-self.offset[1],yaw
    def world(self,x,y,z):
        return np.array([x,y,z])+self.offset

def near(r,slot,case):
    pose=r.p.layout
    raw,orig,T=acquire(r)
    if case=='loss':raw[:]=0
    # Discard gold distractors outside the selected bay, preserving door state input.
    pic=upright(raw)
    gold,_=masks(pic)
    y,x=np.where(gold)
    rays=T.T@np.stack([(x-360)/(360/math.tan(math.radians(46.5))),(y-480)/(360/math.tan(math.radians(46.5))),np.ones(len(y))])
    Y=orig[1]+(HX-.065-orig[0])*rays[1]/np.maximum(.01,rays[0])
    pic[y[abs(Y-(.25+slot*PITCH))>.54],x[abs(Y-(.25+slot*PITCH))>.54]]=0
    raw=cv2.rotate(pic,cv2.ROTATE_90_COUNTERCLOCKWISE)
    r.vision.read(raw,orig-pose.offset,r.d.cam('wrist').xmat,93.,r.p.count<=1000)
    # An ambiguous early vote requires independent, later RGB evidence.
    if r.p.count==1000:
        r.early=r.vision.state
        r.confirmations=[]
    if 1125<=r.p.count<=2125 and r.early=='unknown':
        from wrist_vision import infer
        r.confirmations.append(infer(raw)[2])
        if r.p.count==2125 and min(r.vision.doors)>.5 and min(r.confirmations)>.90:
            r.vision.state='closed'
    r.next_shot+=125

def monitor_approach(r,slot,log,case):
    log['tracking']=[]
    def watch(ms):
        if ms%1500:return
        raw,orig,T=acquire(r)
        if case=='lost_enroute':raw[:]=0
        found=observe(raw,orig,T)
        seen=any(s==slot and k=='lever' for s,k,*_ in found)
        log['tracking'].append(int(seen))
        if len(log['tracking'])>=3 and not any(log['tracking'][-3:]):
            raise ValueError('lost selected lever')
    r.tracking=watch

def inspect_rgb(r,t,log,case,save):
    raw=capture(r.source,r.d)
    if (case=='before_grasp' and t>=6300) or (case=='during_push' and t>=14500):raw[:]=0
    pic=upright(raw)
    gold,teal=masks(pic)
    if save:cv2.imwrite(str(save/('wrist%d.jpg'%t)),pic[:,:,::-1])
    g=int(np.count_nonzero(gold[760:]))
    ratio=round(float(np.mean(teal>0)),4)
    log.setdefault('rgb',{})[str(t)]=[g,ratio]
    if np.std(pic)<4:raise ValueError('image dropout at '+str(t))
    if t==8100:
        visible=sum(a>=400 and b>=.18 for a,b in (log['rgb'][k] for k in ('7500','7700','7900','8100')))
        log.update(visible=visible,gap_ms=r.worst_gap,unlock_ms=r.unlock_time,grasp=bool(r.p.grasped))
        if visible<2:raise ValueError('handle visibility lost during press')
        if not (r.dual_max>=150 and r.p.unlocked and r.worst_gap<=20):raise ValueError('insufficient sustained grip or latch still closed')
    if t==6300 and (g<400 or ratio<.18):raise ValueError('no handle in wrist view')
    if 14500<=t<=22200 and ratio<.12:raise ValueError('lost panel')
    if t==28000 and ratio>.22:raise ValueError('exit view blocked')
def run(o,log):
    r=prepare(o)
    d,p=r.d,r.p
    save=OUT/log['name'] if o.seed in (0,2007,2009,2062,2067,3000,3001) and o.case=='normal' else None
    if save:save.mkdir(exist_ok=True)
    with mj.Renderer(r.m,height=720,width=1200,max_geom=2500) as r.source:
        slot,views=search(r,o,False,save)
        log.update(selected=slot,scan=views)
        if slot is None:return 'no unique visual target'
        monitor_approach(r,slot,log,o.case)
        nav,delta=route_to(r,LANE+slot*PITCH)
        log.update(nav_ms=nav,residual=delta.tolist())
        if max(abs(delta))>.022:return 'alignment'
        p.layout=Frame(slot)
        r.sense=lambda:near(r,slot,o.case)
        r.wait=0
        r.advance(3501)
        v=r.vision
        log.update(early=getattr(r,"early",None),extra=getattr(r,"confirmations",[]),kind=v.kind,door=v.state,obs=len(v.samples),locked=v.locked,rms=v.rms,angle=v.angle)
        if v.position is not None:
            est=v.position+p.layout.offset
            truth=d.site('grasp').xpos.copy()
            log.update(target=est.tolist(),err_mm=round(float(np.linalg.norm(est-truth)*1000),3))
        if save and v.picture is not None:cv2.imwrite(str(save/'lock.jpg'),v.picture[:,:,::-1])
        if not v.locked:return p.failure or 'unconfirmed'
        for t in [6300,7500,7700,7900,8100,14500,18800,22200,28000]:
            r.advance(t-p.count)
            if not p.failure:inspect_rgb(r,t,log,o.case,save)
            if p.done:break
        log.update(unlock_ms=r.unlock_time,tail_ms=r.passed_at,clear_ms=r.exit_at,
            peak_deg=round(float(p.door_peak),3),down_deg=round(float(p.handle_peak),3),
            push_N=round(r.peak_push,3),grip_N=round(r.peak_handle,3),relocked=bool(d.eq_active[p.lock]),
            time=round(d.time,3),through=bool(p.success),step=p.count)
        return 'ok' if p.success and slot==o.slot else p.failure or 'incomplete'

def trial(pair):
    n,case=pair
    o=config(n,case)
    name=case+'_%03d'%n
    row=dict(name=name,config=vars(o))
    try:row['status']=run(o,row)
    except Exception as e:
        row.update(status=str(e),trace=traceback.format_exc())
    (OUT/(name+'.json')).write_text(json.dumps(row,ensure_ascii=False))
    print(row['name'],o.slot,row.get('selected'),row['status'],row.get('residual'),row.get('obs'),row.get('err_mm'),row.get('step'),flush=True)
    return row
if __name__=='__main__':
    start=time.time()
    num=int(sys.argv[1]); first=int(sys.argv[3]) if len(sys.argv)>3 else 0
    cases=[(i,'normal') for i in range(first,first+num)]+[(0,k) for k in ['blind','absent','loss','lost_enroute','before_grasp','during_push']]
    with concurrent.futures.ProcessPoolExecutor(int(sys.argv[2])) as pool:
        results=list(pool.map(trial,cases))
    print(collections.Counter(x['status'] for x in results),round(time.time()-start,2))
