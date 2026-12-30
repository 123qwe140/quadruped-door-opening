"""Only RGB, robot kinematics and proprioceptive base pose enter the estimator."""
from hall import *
from detector import perceive,F
from wrist_vision import shaft
from wide import Frame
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
    def scan(self):
        r=self.r
        a=0
        results=[]
        for angle in [.58,-.58,.20,-.20,0.]:
            for i in range(1330):
                r.d.ctrl[r.p.arm[0]]=a+(angle-a)*smooth(i/1140)
                drive(r,0.,0.)
            a=angle
            *_,hits=self.read('blind')
            if hits:results.append(hits[0][1])
        self.log['scan']=[p.round(4).tolist() for p in results]
        if len(results)<2:raise ValueError('no reliable YOLO lever')
        xyz=np.median(results,axis=0)
        if sum(np.linalg.norm(q-xyz)<.32 for q in results)<2:raise ValueError('depth disagreement')
        # Map association only after obtaining the 3D point; no known wall-plane projection.
        s=round(xyz[1]/PITCH)
        if s not in (-1,0,1) or abs(xyz[1]-s*PITCH)>.37:raise ValueError('no matching bay')
        self.slot=s
        self.frame0=Frame(s)
        self.smooth_y=float(np.clip(xyz[1]+.026-s*PITCH,-.15,.15))
        return s
    def steer(self,ms):
        *_,hits=self.read('lost_enroute')
        valid=[q[1] for q in hits if abs(q[1][1]-self.slot*PITCH)<.35]
        self.history.append(bool(valid))
        if len(self.history)>=4 and not any(self.history[-4:]):raise ValueError('visual target lost')
        dx=START-self.r.d.qpos[0]
        if valid:
            dy=valid[0][1]+.026-self.slot*PITCH
            self.smooth_y=.58*self.smooth_y+.42*float(np.clip(dy,-.12,.12))
        corr=self.smooth_y*smooth((dx-.50)/1.25)
        self.cmd.append(round(1000*corr,2))
        return corr
    def near(self):
        r=self.r
        raw,O,T,R,hits=self.read('loss')
        # The YOLO box picks the ROI. Refine its shank edges at native resolution.
        good=[q for q in hits if abs(q[1][1]-self.slot*PITCH)<.19]
        pic=upright(raw)
        gold,_=masks(pic)
        if good:
            x,y,w,h=good[0][2]
            gold[y:y+h,x:x+w]=0
        pic[gold>0]=0
        raw=cv2.rotate(pic,cv2.ROTATE_90_COUNTERCLOCKWISE)
        v=r.vision
        v.read(raw,O-self.frame0.offset,R,93.,r.p.count<=1000)
        if r.p.count==1000:
            self.early=v.state
            self.extra=[]
        if 1125<=r.p.count<=2125 and self.early=='unknown':
            from wrist_vision import infer
            self.extra.append(infer(raw)[2])
            if r.p.count==2125 and min(v.doors)>.5 and min(self.extra)>.9:v.state='closed'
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
