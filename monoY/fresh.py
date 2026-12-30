from hall import *
from patches import *
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

def generate(k):
    rng=np.random.default_rng(78044+k)
    u=rng.uniform
    o=config(17000+k)
    r=prepare(o)
    m,d=r.m,r.d
    idx=m.jnt_qposadr[m.actuator_trnid[r.p.arm[0],0]]
    frames=[]
    with mj.Renderer(m,height=720,width=960,max_geom=2500) as r.source:
        for n in range(52):
            far=n%3!=0
            z=u(.955,1.083)
            place(m,u(-.035,.035),z,u(.052,.07))
            d.qpos[idx]=u(-.68,.68) if far else u(-.05,.05)
            spawn(r,u(-4.35,-1.04) if far else u(-1.0,.015),LANE+o.slot*PITCH+(u(-1.16,1.16) if far else u(-.06,.06)),u(-.17,.17) if far else u(-.03,.03))
            raw,origin,T=acquire(r)
            pic=upright(raw)
            # Geometry available exclusively in synthetic-data labeling.
            aim=d.geom('grip').xpos
            objects=[(0,aim)]
            sorts=['knob','bar'][::o.order]
            for s in [-1,0,1]:
                if s==o.slot:continue
                knob=sorts.pop()=='knob'
                objects.append((1 if knob else 2,[HX-(.12 if knob else .115),s*PITCH+.25-(.34 if knob else 0),1.02 if knob else 1.]))
            centers=[]
            for cat,pos in objects:
                a,b,c=T@(pos-origin)
                if c>.08:centers.append((cat,360+F*a/c,480+F*b/c,c))
            for tile,rect,box,mask in regions(pic,rng):
                x,y,w,h=rect
                label=-1
                depth=0
                for c,a,b,D in centers:
                    if x-1<=a<=x+w+1 and y-1<=b<=y+h+1:
                        label=c
                        depth=D
                        break
                if label<0 and rng.random()>.12:continue
                if label==0 and w<1.45*h:continue
                tile=cv2.convertScaleAbs(tile,alpha=u(.72,1.17),beta=u(-7,7))
                frames.append((tile,label,box,depth_vector(rect,mask),depth,w))
    data=[np.array(b) for b in zip(*frames)]
    np.savez('monoY/tiles/%02d.npz'%k,*data)
    print(k,len(frames),np.bincount(data[1]+1),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool:list(pool.map(generate,range(100,112)))
