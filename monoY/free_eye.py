"""Only RGB, robot kinematics and proprioceptive base pose enter the estimator."""
from hall import *
from detector import perceive,F
from wrist_vision import shaft
from wide import Frame as Base
class Frame(Base):
    def local(self,x,y,yaw):
        return x-self.offset[0],y-self.offset[1],yaw
from camera_fixture import options
from pathlib import Path
import json
class Eye:
    def __init__(self,r,case,log):
        self.r,self.case,self.log=r,case,log
        self.fk=mj.MjData(r.m)
        self.adr=r.m.jnt_qposadr[r.m.actuator_trnid[r.p.arm,0]]
        self.name=r.m.camera('wrist').id
        self.n=0
        self.cmd=[]
        self.history=[]
    def frame(self,stage):
        r=self.r
        m,d=r.m,r.d
        a=self.fk
        # Only replicate the robot free base and arm encoder readings.
        a.qpos[:7]=d.qpos[:7]
        a.qpos[self.adr]=d.qpos[self.adr]
        mj.mj_kinematics(m,a)
        mj.mj_camlight(m,a)
        R=a.cam_xmat[self.name].reshape(3,3).copy()
        T=np.stack([R[:,1],R[:,0],-R[:,2]])
        raw=capture(r.source,d)[:,120:1080].copy()
        if self.case==stage:raw[:]=0
        self.n+=1
        return raw,a.cam_xpos[self.name].copy(),T,R
    def read(self,stage):
        raw,O,T,R=self.frame(stage)
        found=[]
        for label,prob,(x,y,w,h),depth,mask in perceive(upright(raw)):
            if label!=0 or not .1<depth<6:continue
            vec=np.array([(x+.42*w-360)/F,(y+.5*h-480)/F,1.])
            point=O+depth*(T.T@vec)
            if .68<point[2]<1.40:
                found.append((prob,point,(x,y,w,h),depth))
        return raw,O,T,R,sorted(found,key=lambda z:-z[0])
    def measure(self,raw,O,T,hit):
        prob,pt,(x,y,w,h),D=hit
        _,door=masks(upright(raw))
        # Find both panel edges above and below the YOLO box. The upright panel
        # is 0.90 m across. Solve the two edge rays for its location.
        candidates=[]
        for rise in [.21,.33,-.18,-.32,.43]:
            j=int(y+.5*h-rise*F/D)
            a=int(x+w*.5)
            if not 5<j<954:continue
            row=door[j]>0
            if not row[a]:continue
            L=np.where(~row[:a])[0]
            R=np.where(~row[a:])[0]
            if not L.size or not R.size:continue
            l=L[-1]+1
            u=R[0]+a
            if l<2 or u>718 or u-l<40:continue
            rays=T.T@np.array([[(l-360)/F,(u-360)/F],[(j+.5-480)/F]*2,[1.,1.]])
            if min(rays[0])<.25:continue
            q=rays[1]/rays[0]
            if q[0]-q[1]<.08:continue
            X=.90/(q[0]-q[1])
            est=np.array([O[0]+X+.020,O[1]+X*q[0]])
            if np.linalg.norm(est-(pt[:2]+[.06,.726]))<.28:
                candidates.append(est)
        return np.median(candidates,axis=0) if len(candidates)>1 else None

    def update(self,hinge):
        # Convert the existing door-relative reference to the measured frame.
        self.frame0.dx,self.frame0.dy=hinge
        self.frame0.offset[:2]=hinge-[HX,HY]

    def scan(self):
        r=self.r
        a=0
        points=[]
        self.hinges=[]
        for angle in [.58,-.58,.20,-.20,0.]:
            for i in range(1330):
                r.d.ctrl[r.p.arm[0]]=a+(angle-a)*smooth(i/1140)
                drive(r,0.,0.)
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
    def steer(self,ms):
        raw,O,T,R,hits=self.read('lost_enroute')
        delta=self.frame0.offset
        ok=[q for q in hits if abs(q[1][1]-delta[1])<.4]
        self.history.append(bool(ok))
        if len(self.history)>=4 and not any(self.history[-4:]):raise ValueError('visual target lost')
        if ok:
            hinge=self.measure(raw,O,T,ok[0])
            if hinge is not None:
                self.hinges.append(hinge)
                if not self.frozen:
                    self.update(np.median(self.hinges[-3:],axis=0))
                    if START+delta[0]-self.r.d.qpos[0]<.38:self.frozen=True
        self.cmd.append((1000*(delta[:2]-self.start[:2])).round(1).tolist())
        return delta[:2]
    def near(self):
        r=self.r
        raw,O,T,R,hits=self.read('loss')
        # The YOLO box picks the ROI. Refine its shank edges at native resolution.
        good=[q for q in hits if abs(q[1][1]-self.frame0.offset[1])<.19]
        pic=upright(raw)
        gold,_=masks(pic)
        if good:
            x,y,w,h=good[0][2]
            gold[y:y+h,x:x+w]=0
        pic[gold>0]=0
        raw=cv2.rotate(pic,cv2.ROTATE_90_COUNTERCLOCKWISE)
        v=r.vision
        v.read(raw,O-self.frame0.offset,R,93.,r.p.count<=1000)
        if r.p.count<=1000 and good:
            edge=self.measure(raw,O,T,good[0])
            if edge is not None and np.linalg.norm(edge-[self.frame0.dx,self.frame0.dy])<.035:self.log["panel_votes"]=self.log.get("panel_votes",0)+1
        if r.p.count==1000:
            self.early=v.state
            self.extra=[]
        if 1125<=r.p.count<=2125 and self.early=='unknown':
            from wrist_vision import infer
            self.extra.append(infer(raw)[2])
            if r.p.count==2125 and np.mean(v.doors)>.5 and np.median(self.extra)>.95 and np.mean(self.extra)>.9 and self.log.get("panel_votes",0)>=5:v.state='closed'
        r.next_shot+=125

    def correct(self):
        r=self.r
        raw,O,T,R=self.frame('servo_loss')
        if np.std(raw)<4:raise ValueError('servo image missing')
        pic=upright(raw)
        gold,_=masks(pic)
        pos=r.vision.position
        end=pos+self.frame0.offset+[0.,.048,0.]
        def project(pt):
            u,v,z=T@(pt-O)
            rr=.009
            dz=z*z-rr*rr
            return np.array([360+F*(u*z-rr*np.sqrt(dz+u*u))/dz,480+F*v/z])
        # Reject oblique/end-of-FOV measurements: the tip cylinder no longer
        # presents the frontal silhouette represented by this image Jacobian.
        if (T@(end-O))[2]<.14 or abs(T[2,2])>.34 or abs(T[2,1])>.16:return
        q=project(end)
        if not (24<q[0]<675 and 25<q[1]<925):return
        n,_,rects,_=cv2.connectedComponentsWithStats(gold,8)
        for x,y,w,h,size in rects[1:].tolist():
            if abs(x-q[0])>23 or w<60 or y>q[1]+20 or y+h<q[1]-20:continue
            a=x+round(.009*F/(T@(end-O))[2])
            if a+6>=720:continue
            cols=gold[y:y+h,a+2:a+6]>0
            if not cols.any(axis=0).all():continue
            center=y+np.median((cols.argmax(0)+h-cols[::-1].argmax(0))*.5)
            e=np.array([x,center])-q
            J=np.column_stack([(project(end+delta)-q)*10000 for delta in np.eye(3)[1:]*.0001])
            if np.linalg.cond(J)>6 or np.max(abs(e))>25:continue
            step=np.linalg.solve(J,e)
            step=np.sign(step)*np.maximum(abs(step)-.00065,0.)
            shift=np.clip(.66*step,-.003,.003)
            pos[1:]+=shift
            self.log['servo'].append([r.p.count,*e.round(2).tolist(),*(shift*1000).round(3).tolist()])
            return
