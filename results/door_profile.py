import sys, math, os
sys.path.insert(0,'IADC-MuJoCo-1.0/lab')
from passage import *
import door_reference as dr
class Layout:
    def world(self,*pt): return np.array(pt)
    def place(self,w,dog,key):
        b=w.find(".//body[@name='lever']")
        for g in w.find(".//body[@name='door']").findall("geom"):
            x,y,z=map(float,g.get('pos').split())
            if abs(z-1.300833)<1e-4:g.set("pos",vec([x,y,dr.HZ]))
        b.set('pos',vec([-.06,-.8,dr.HZ]))
def trial(h=1.02,gap=16,k=12):
    dr.HZ=h
    m,d=mobile(Layout())
    p=Passage(m,d)
    m.jnt_stiffness[m.joint('hinge').id]=k
    v=np.zeros(6)
    stats={}
    while not p.done:
        t=p.count/1000
        n=0
        if p.count%5==0:
            x,speed,pt,g,stage=reference(t)
            g-= (16-gap)*(smooth((t-6.4)/.5)-smooth((t-9.95)/.25))
            sample=x,speed,pt,g,stage
        p.step(m,d,sample)
        a,b=0,0
        for i,(u,vv) in enumerate(d.contact.geom):
            if u in p.fingers or vv in p.fingers:
                if p.grip in (u,vv) or p.panel in (u,vv):
                    mj.mj_contactForce(m,d,i,v)
                    if p.grip in (u,vv):a+=v[0]
                    else:b+=v[0]
        f=stats.setdefault(p.stage,[0,0,0,0,0,0,0])
        f[0]+=1; f[1]+=p.grasped; f[2]+=p.touching; f[3]=max(f[3],a); f[4]=max(f[4],b);f[5]+=a;f[6]+=b
    print(h,gap,k,p.count,p.failure,p.success,round(p.handle_peak,3),round(p.door_peak,3), flush=True)
    for s,f in stats.items():
        if max(f[3:]):print(s,f[:3],np.round([f[3],f[4],f[5]/f[0],f[6]/f[0]],2))
    if p.failure:
        print([(m.geom(u).name,m.geom(v).name) for u,v in d.contact.geom])
if __name__=='__main__':
    import concurrent.futures
    with concurrent.futures.ProcessPoolExecutor(4) as pool:
        list(pool.map(trial,[1.300833,1.02,1.02,1.02],[16,16,14,12]))
