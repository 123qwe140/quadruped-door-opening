from fixture import scene
from free_eye import *
from free_chase import route_to
from wide import inspect_rgb
import time,concurrent.futures,traceback,collections,sys
OUT=Path(os.getenv('RESULTS_DIR','monoY/pilot'))
OUT.mkdir(exist_ok=True)
def control(r,t):
    if t<11.35:return CameraDoor.command(r,t)
    # Push admittance uses measured finger load and planned door motion,
    # without reading hinge angle, angular velocity, or door orientation.
    x,speed,pt,gap,st=plan(t)
    if pt is not None:
        pt[2]+=.09*(1-smooth((t-22.08)/.52))
        if 11.5<t<22.6:
            a=math.radians(ref.push_angle_deg(t))
            w=math.radians(ref.push_angle_deg(t+.005)-ref.push_angle_deg(t))/.005
            if t<22.08:
                wanted=np.clip((6.*a+16*max(w,0))/.77+2.,4.,29.)
                r.offset=float(np.clip(.96*r.offset+.000011*(wanted-r.avg_p),-.003,.0025))
            pt+=r.offset*np.array([np.cos(a),np.sin(a),0])*(1-smooth((t-22.08)/.52))
    return x,speed,pt,gap,st

def run(o,log):
    r=scene(o)
    d,p=r.d,r.p
    eye=Eye(r,o.case,log)
    with mj.Renderer(r.m,height=720,width=1200,max_geom=2500) as r.source:
        eye.scan()
        log.update(corrections=eye.cmd,tracking=eye.history)
        r.tracking=eye.steer
        nav,delta=route_to(r,LANE)
        log.update(nav_ms=nav,residual=delta.tolist())
        if max(abs(delta))>.022:return 'alignment'
        p.layout=eye.frame0
        log['offset']=p.layout.offset.tolist()
        # Diagnostic only. Not fed back to the controller.
        slot=round(p.layout.offset[1]/PITCH)
        log['selected']=slot
        r.sense=eye.near
        r.command=lambda t:control(r,t)
        r.wait=0
        r.advance(3501)
        v=r.vision
        log.update(kind=v.kind,door=v.state,obs=len(v.samples),locked=v.locked,rms=v.rms,servo=[])
        if not v.locked:return p.failure or 'unconfirmed'
        truth=d.site('grasp').xpos.copy()
        if o.case.startswith('bias'):v.position[1:]+=[.005,-.006]
        def error():return float(np.linalg.norm(v.position+p.layout.offset-truth)*1000)
        log.update(initial_mm=error())
        for t in range(3550,5451,100):
            r.advance(t-p.count)
            if p.failure:return p.failure
            if o.case!='bias_off':eye.correct()
        log.update(after_mm=error(),frames=eye.n,target=(v.position+p.layout.offset).tolist())
        if o.case!='bias_off' and len(log['servo'])<3:return 'lost tip during reach'
        for t in [6300,7500,7700,7900,8100,14500,18800,22200,28000]:
            r.advance(t-p.count)
            if not p.failure:inspect_rgb(r,t,log,o.case,None)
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
    print(row['name'],o.slot,row.get('selected'),row['status'],row.get('residual'),row.get('obs'),row.get('after_mm'),row.get('step'),flush=True)
    return row
if __name__=='__main__':
    start=time.time()
    num=int(sys.argv[1]); first=int(sys.argv[3]) if len(sys.argv)>3 else 0
    cases=[(i,'normal') for i in range(first,first+num)]+[(0,k) for k in ['blind','absent','loss','lost_enroute','servo_loss','bias_on','bias_off','before_grasp','during_push']]
    cases+=[(n,k) for n in range(110,119) for k in ("bias_on","bias_off")]
    with concurrent.futures.ProcessPoolExecutor(int(sys.argv[2])) as pool:
        results=list(pool.map(trial,cases))
    print(collections.Counter(x['status'] for x in results),round(time.time()-start,2))
