"""Live vision handoff. Only the fixture sets scene geometry. No target fallback."""
from door_run import *
from camera_fixture import Fixture,place,capture
from wrist_vision import Vision
import cv2

# World coordinate offsets for the test fixtures, never passed to the estimator.
PRESETS=[(0.,1.020,.060),(.018,1.057,.064),(-.016,.988,.056),(.008,1.041,.058)]
class CameraDoor(DoorRun):
    def __init__(self,kind='lever',index=0):
        self.m,self.d=mobile(Fixture(kind))
        self.index=index
        self.source=None
        self.filter=None
        self.reset()

    def reset(self):
        place(self.m,*PRESETS[self.index])
        super().reset()
        self.vision=Vision()
        self.next_shot=0
        self.lock_time=None
        self.overlay=None
        self.seq=-1
        self.wait=1250

    def handle(self,msg):
        if msg=='vary':
            self.index=(self.index+1)%len(PRESETS)
            self.reset()
        else: super().handle(msg)

    def sense(self):
        raw=capture(self.source,self.d)
        if self.filter is not None:raw=self.filter(raw)
        cam=self.d.cam('wrist')
        self.vision.read(raw,cam.xpos,cam.xmat,float(self.m.cam_fovy[self.m.camera('wrist').id]),self.p.count<=1000)
        self.next_shot+=125

    def advance(self,n):
        if not self.paused and not self.p.done and self.next_shot==0:self.sense()
        super().advance(n)

    def tick(self):
        if self.p.count==self.next_shot and self.next_shot<=3500:self.sense()
        if self.p.count==3500:
            if not self.vision.confirm():
                self.p.failure=self.vision.err+'，已停止'
                return
            self.lock_time=self.p.count
        super().tick()

    def command(self,t):
        x,v,pt,gap,stage=super().command(t)
        if pt is not None and t<11.35:
            if not self.vision.locked:raise ValueError('拒绝使用未经确认的目标')
            # Express the original grasp segment relative to its TCP origin, then
            # anchor it to the measured point. Transition back to the panel task.
            weight=1-smooth((t-10.7)/.65)
            nominal=np.array([HX-.06,HY-.70,1.02])
            pt=pt+(self.vision.position-nominal)*weight
        return x,v,pt,gap,stage

    def data(self):
        row=super().data()
        v=self.vision
        row.update(kind=v.kind,doorState=v.state,lockedTarget=v.locked,frames=len(v.samples),
            xyz=None if v.position is None else (v.position*1000).round(1).tolist(),
            rms=None if v.rms is None else round(v.rms,3),pitch=round(v.angle,2),fixture=self.index)
        if v.kind in v.other and v.approx is not None:
            row.update(xyz=(v.approx[0]*1000).round(1).tolist(),rms=round(v.approx[1],3),frames=len(v.other[v.kind]),pitch=None)
        if self.p.count<=3500 and not self.p.failure:row['note']='腕部视觉定位'
        if self.p.count>3500 and self.p.count<3800 and v.locked:row['note']='已锁定握点'
        return row

    def camera(self,choice,cam,opt):
        idx=super().camera(choice,cam,opt)
        opt.geomgroup[5]=0
        if idx==3:opt.geomgroup[4]=1
        return idx

    def decorate(self,pixels,idx):
        v=self.vision
        if v.picture is None or (idx!=5 and (idx!=0 or self.p.count>5050)):return pixels
        H,W=pixels.shape[:2]
        w,h=(W,H) if idx==5 else (round(.38*W),round(.37*H))
        key=(w,h,v.version,v.locked,bool(self.p.failure))
        if self.seq!=key:
            self.seq=key
            box=v.best[1] if v.best else None
            x,y,b,a=box or (0,120,720,720)
            scale=min(w/min(720,max(168,b*1.52)),h/min(960,max(96,a*2.25)))
            ox,oy=w*.5-(x+b*.5)*scale,h*.54-(y+a*.5)*scale
            out=cv2.warpAffine(v.picture,np.array([[scale,0,ox],[0,scale,oy]]),(w,h),borderValue=(17,27,36))
            unit=max(1,round(w/320))
            mint=(90,255,201)
            ink=(12,27,37)
            if box:
                def at(u,vv):return (round(ox+u*scale),round(oy+vv*scale))
                cv2.rectangle(out,at(x-3,y-3),at(x+b+3,y+a+3),mint,2*unit,cv2.LINE_AA)
                if v.position is not None and v.best[2] is not None:
                    origin,T,f,_=v.samples[-1]
                    u,vv,z=T@(v.position-origin)
                    center=at(360+f*u/z,480+f*vv/z)
                    for col,k in [(ink,5),((255,255,255),2)]:
                        cv2.drawMarker(out,center,col,cv2.MARKER_CROSS,24*unit,k*unit,cv2.LINE_AA)
            label='LOCKED' if v.locked else 'STOP' if self.p.failure else 'SCAN'
            cv2.rectangle(out,(0,0),(w,int(w*.087)),ink,-1)
            cv2.putText(out,'WRIST RGB   /   '+label,(int(.036*w),int(.061*w)),cv2.FONT_HERSHEY_SIMPLEX,w/620,mint,unit,cv2.LINE_AA)
            cv2.rectangle(out,(0,0),(w-1,h-1),mint if box else (133,152,164),2*unit)
            self.overlay=out
        if idx==5:return self.overlay
        top=round(.155*H)
        right=W-round(.023*W)
        pixels[top:top+h,right-w:right]=self.overlay
        return pixels

