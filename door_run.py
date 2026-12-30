"""3.3/3.4 passively hinged door, 1 ms contact observation, 5 ms coordinated commands."""
import math, time, sys, os
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'IADC-MuJoCo-1.0'/'lab'))
os.environ['DOOR_MODE']='push'
import mujoco as mj
import numpy as np
import door_reference as ref
from passage import Passage, mobile, reference, smooth, HX, HY, LANE, SWEEP_END
from build import vec,box,element,shape,reset as reset_state
def plan(t):
    x,v,pt,g,stage=reference(t)
    if pt is not None:
        pt[2]+=(1.02-ref.HZ)*(1-smooth((t-10.7)/.65))
    return x,v,pt,g,stage

class Bench:
    def place(self,w,dog,key):
        panel=w.find(".//body[@name='door']")
        lever=panel.find("body[@name='lever']")
        for g in panel.findall('geom'):
            x,y,z=map(float,g.get('pos').split())
            if abs(z-ref.HZ)<1.e-5:g.set('pos',vec([x,y,1.02]))
        lever.set('pos',vec([-.06,-.8,1.02]))
        lever.find("geom[@name='grip']").set("size","0.009")
        flange=dog.find(".//body[@name='arm_flange_link']")
        element(flange,'camera',name='wrist',pos=[.08,-.078,.058],xyaxes=[1,0,0,0,-1,0],fovy=93)
        box(flange,[.08,-.078,.042],[.042,.013,.012],'graphite')
        # Side walls terminate at jambs. The near wall is cut away for camera views.
        for sign,base in ((1,HY+.116),(-1,HY-.99)):
            group=4 if sign<0 else 2
            shape(w,'box',[HX,base+sign*.76,1.12],[.049,.76,1.12],'ivory',group=group,name='wall_'+str(group))
            for side in [-1,1]:
                for high,thick,mat in ((.063,.063,'graphite'),(1.3,.019,'jade'),(1.36,.004,'jade'),(2.18,.06,'alloy')):
                    box(w,[HX+side*.051,base+sign*.76,high],[.003,.76,thick],mat,group=group)
                for i in range(4):
                    box(w,[HX+side*.051,base+sign*(.12+.35*i),1.12],[.002,.003,.96],'alloy',group=group)
        # Visible thresholds and a contrasting release-side indicator.
        box(w,[HX,.25,.0003],[.055,.455,.00025],'alloy')
        for side in [-1,1]:
            box(w,[HX+side*.058,-.25,1.17],[.006,.026,.048],'graphite')
            box(w,[HX+side*.065,-.25,1.17],[.002,.018,.03],'orange',name='lamp_'+str(side))
        for gx in [-1.45,2.9]:
            for gy in [-.44,.77]:
                box(w,[gx,gy,.0006],[.115,.011,.00045],'alloy')
        for x in [-1.5,-.65,.18,1.05,1.9,2.75]:
            box(w,[x,1.66,.0008],[.33,.01,.0005],'alloy')

class DoorRun:
    def __init__(self):
        self.m,self.d=mobile(Bench())
        self.reset()

    def reset(self):
        m,d=self.m,self.d
        reset_state(m,d)
        self.p=Passage(m,d)
        self.force=np.zeros(6)
        self.peak_handle=self.peak_push=self.grip=self.press=0.
        self.offset=self.adapt=self.avg_g=self.avg_p=0.
        self.lost=self.dual=self.dual_max=self.unlock_time=0
        self.passed_at=self.exit_at=self.release_at=None
        self.min_support=4
        self.tilt=self.maxTilt=0.
        self.factor=1.
        self.paused=False
        self.last_msg=time.monotonic()
        self.wait=900
        self.worst_gap=0
        self.contact_time=0
        self.limit=65.
        self.both_at_unlock=False

    def command(self,t):
        x,speed,pt,gap,stage=plan(t)
        if pt is not None and t>=10.7:
            pt[2]+=(1.195-1.105)*smooth((t-10.7)/.65)*(1-smooth((t-22.08)/.52))
        # Grip aperture correction in mm from total measured finger normal force.
        if 6.85<t<9.95:
            self.adapt=np.clip(self.adapt+.004*(self.avg_g-21),-1.8,2.5)
        gap+=(self.adapt-8)*(smooth((t-6.4)/.5)-smooth((t-9.95)/.25))
        if 11.5<t<22.08:
            # Compliant motion normal to the measured leaf. Limit correction to 3 mm.
            desired=np.clip((self.m.jnt_stiffness[self.m.joint('hinge').id]*self.d.qpos[-2]+16*max(self.d.qvel[-2],0))/.77+2.,4.,29.)
            self.offset=float(np.clip(.96*self.offset+0.000011*(desired-self.avg_p),-.003,.0025))
        if 11.5<t<22.6:
            pt+=self.offset*self.d.body("door").xmat.reshape(3,3)[:,0]*(1-smooth((t-22.08)/.52))
        return x,speed,pt,gap,stage

    def tick(self):
        p,m,d=self.p,self.m,self.d
        t=p.count*.001
        sample=self.command(t) if p.count%5==0 else None
        p.step(m,d,sample)
        if p.failure:return
        self.grip=self.press=0.
        for i,(a,b) in enumerate(d.contact.geom):
            if a in p.fingers or b in p.fingers:
                if p.grip in (a,b) or p.panel in (a,b):
                    mj.mj_contactForce(m,d,i,self.force)
                    if p.grip in (a,b):self.grip+=float(self.force[0])
                    else:self.press+=float(self.force[0])
        self.peak_handle=max(self.peak_handle,self.grip)
        self.peak_push=max(self.peak_push,self.press)
        self.avg_g+=.08*(self.grip-self.avg_g)
        self.avg_p+=.08*(self.press-self.avg_p)
        self.dual=self.dual+1 if p.grasped else 0
        self.dual_max=max(self.dual,self.dual_max)
        self.min_support=min(self.min_support,p.supported)
        if p.unlocked and not self.unlock_time:
            self.unlock_time=p.count
            self.both_at_unlock=p.grasped
        if 7<t<9.9:
            self.lost=0 if p.grasped else self.lost+1
            self.worst_gap=max(self.lost,self.worst_gap)
        if p.touching:self.contact_time+=1
        if max(self.grip,self.press)>self.limit:p.failure='接触力超过仿真保护值'
        elif self.lost>100:p.failure='按压时夹持丢失'
        elif t>7.05 and self.dual_max<150:p.failure='未确认连续夹持'
        if p.count%5==0:
            self.tilt=math.degrees(math.acos(min(1.,float(d.body("base_link").xmat[8]))))
            self.maxTilt=max(self.maxTilt,self.tilt)
            rear=p.rear(m,d)
            if rear>HX+.055 and self.passed_at is None:self.passed_at=p.count
            if rear>SWEEP_END and self.exit_at is None:self.exit_at=p.count
            if t>22.08 and not p.touching and self.release_at is None:
                self.release_at=p.count
                if rear<=HX+.055:p.failure='车尾尚未通过门框'
            if p.success and not (self.passed_at and self.exit_at and self.release_at and self.passed_at<=self.release_at and self.unlock_time):
                p.success=False
                p.failure='过门复核未通过'
        if p.failure:p.success=False

    def advance(self,n):
        if self.paused:return
        if self.wait:
            used=min(n,self.wait)
            self.wait-=used
            n-=used
        for i in range(round(n*self.factor)):
            if self.p.done:break
            self.tick()

    def handle(self,msg):
        self.last_msg=time.monotonic()
        if msg=='restart':self.reset()
        elif msg=='pause' and not self.p.done:self.paused=True
        elif msg=='play':self.paused=False
        elif msg=='slow':self.factor=.5
        elif msg=='normal':self.factor=1.
        elif msg=='halt' and not self.p.done:self.p.failure='手动停止'

    def data(self):
        d,p=self.d,self.p
        angle,handle=np.degrees(d.qpos[-2:])
        return dict(mode='stop' if p.failure else 'success' if p.success else 'passage',t=round(d.time,3),note=p.failure or ('已通过 · 门已回锁' if p.success else p.stage),
            pause=self.paused,rate=self.factor,angle=round(float(angle),1),handle=round(float(handle),1),
            grip=round(self.avg_g,1),push=round(self.avg_p,1),rear=round(float(p.rear(self.m,d)-HX-.055),3),
            peak=round(float(p.door_peak),2),down=round(float(p.handle_peak),2),
            peakGrip=round(self.peak_handle,2),peakPush=round(self.peak_push,2),
            unlocked=bool(p.unlocked),locked=bool(d.eq_active[p.lock]),clear=bool(p.cleared),
            dual=self.dual,grasp=bool(p.grasped),support=p.supported,through=bool(self.passed_at),
            touching=bool(p.touching),tilt=round(self.tilt,2))

    def camera(self,choice,cam,opt):
        t=self.d.time
        p=self.p
        idx=int(choice) if choice!='auto' else (0 if t<5.05 else 2 if t<10.62 else 0 if t<16.65 else 4 if t<20.2 else 1)
        opt.geomgroup[4]=0
        for side in ('-1','1'):
            self.m.geom('lamp_'+side).matid[0]=self.m.mat('orange' if self.d.eq_active[p.lock] else 'accent').id
        if idx==3:
            cam.type=mj.mjtCamera.mjCAMERA_FIXED
            cam.fixedcamid=self.m.camera('wrist').id
            return idx
        cam.type=mj.mjtCamera.mjCAMERA_FREE
        x=float(self.d.qpos[0])
        g=self.d.site('grasp').xpos
        if idx==0:
            target=[min(.92,max(-.06,.52*x+.17)),.20,.94]
            dist,az,el=4.46-.34*smooth(t/3.45),52,-17
        elif idx==1:
            target=[max(1.12,.5*x+.435),.21,.91]
            dist,az,el=4.24+.47*smooth((t-21)/2.7),127,-21
        elif idx==4:
            target=[min(1.37,max(.44,.55*x+.28)),.18,.38]
            dist,az,el=3.85,89.99,-77
        else:
            target=[g[0]-.022,g[1],g[2]+.008]
            dist,az,el=.62,37,-9
        cam.lookat[:]=target
        cam.distance=dist
        cam.azimuth=az
        cam.elevation=el
        return idx

