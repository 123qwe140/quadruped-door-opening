import numpy as np,math
from vision_door import *
from passage import START

def spawn(r,x,y,yaw):
    d=r.d
    d.qpos[:2]=[x,y]
    d.qpos[3:7]=[math.cos(yaw/2),0,0,math.sin(yaw/2)]
    mj.mj_forward(r.m,d)

def drive(r,u,b):
    p,d,m=r.p,r.d,r.m
    p.drive(m,d,u,b)
    for a,c in d.contact.geom:
        if a==p.floor and c in p.tyres:continue
        if a in p.fingers and c in p.fingers:continue
        raise ValueError('contact '+str((m.geom(a).name,m.geom(c).name)))
    if d.body('base_link').xmat[8]<.98:raise ValueError('tilt')

def route_to(r,lane,debug=False):
    d,p=r.d,r.p
    offset=u=b=0.
    for ms in range(36000):
        if ms%500==0 and hasattr(r,'tracking'):forward,offset=r.tracking(ms)
        if ms%10==0:
            x,y,yaw=p.pose(d)
            dx=START+forward-x
            dy=lane+offset-y
            target=max(-.44,min(.44,math.atan2(dy*1.65,max(dx,.24))))
            if dx<.14:target*=max(0,dx/.14)
            er=yaw-target
            v=min(.43,max(-.1,2.9*dx))*max(0.,1.-abs(er)*5.5)
            u=max(u-.006,min(u+.006,v))
            diff=max(-.54,min(.54,er*(14. if abs(dx)<.11 else 7.5)))
            b=max(b-.024,min(b+.024,diff))
            if debug and ms%1000==0:print(ms,np.round([dx,dy,yaw,target,u,b],3))
            if abs(dx)<.001 and abs(yaw)<.006:break
        drive(r,u,b)
    return ms,np.round([dx,dy,yaw],4)

if __name__=='__main__':
    r=CameraDoor()
    for i,y in enumerate([.4,-.4,.3,-.25,.23,-.14,.15,-.08,.07,0.]):
        r.reset()
        spawn(r,-2.9,LANE+y,.09)
        print(y,route_to(r,LANE,i==0))
