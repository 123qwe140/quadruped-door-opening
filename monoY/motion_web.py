from free_eye import *
def scan(self):
    r=self.r
    a=0
    points=[]
    self.hinges=[]
    for angle in [.58,-.58,.20,-.20,0.]:
        for i in range(1330):
            r.d.ctrl[r.p.arm[0]]=a+(angle-a)*smooth(i/1140)
            drive(r,0.,0.)
            yield
        a=angle
        raw,O,T,R,hits=self.read('blind')
        if hits:
            points.append(hits[0][1])
            hinge=self.measure(raw,O,T,hits[0])
            if hinge is not None:self.hinges.append(hinge)
    self.log['scan']=[p.round(4).tolist() for p in points]
    if len(points)<2:raise ValueError('no reliable YOLO lever')
    xyz=np.median(points,axis=0)
    if sum(np.linalg.norm(q-xyz)<.32 for q in points)<2:raise ValueError('depth disagreement')
    self.frame0=Frame(0)
    self.update(np.median(self.hinges,axis=0) if self.hinges else xyz[:2]+[.06,.726])
    self.log['first']=self.frame0.offset.tolist()
    self.start=self.frame0.offset.copy()
    self.frozen=False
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
        yield
    return ms,np.round([dx,dy,yaw],4)

