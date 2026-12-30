"""View the same simulated robot while its search, drive and reach routines run."""
from shift_run import scene,control,inspect_rgb
from free_eye import *
import time
from motion_web import scan,route_to

class DisplayEye(Eye):
    def read(self,stage):
        raw,O,T,R,hits=super().read(stage)
        self.reads+=1
        self.scan_count+=int(stage=='blind')
        if hits:
            prob,point,rect,depth=hits[0]
            self.snap=(upright(raw),rect,prob,depth,O,T)
            self.stamp=self.r.d.time
        return raw,O,T,R,hits

class Live:
    def __init__(self,seed):
        self.seed=seed
        self.o=config(seed)
        self.r=r=scene(self.o)
        self.d,self.m,self.p=r.d,r.m,r.p
        self.log={'servo':[]}
        self.eye=e=DisplayEye(r,'normal',self.log)
        e.snap=None
        e.reads=e.scan_count=0
        self.state='scan'
        self.factor=1.
        self.paused=False
        self.wait=750
        self.last_msg=time.monotonic()
        self.path=self.motion()
        self.startpos=self.d.qpos[:2].copy()
        self.viewonly=np.where((self.m.geom_bodyid==0)&(self.m.geom_pos[:,2]>2.6))[0]
        pos=self.m.geom_pos
        static=self.m.geom_bodyid==0
        # Cut away only the near side wall for observers; also the back wall on exit.
        edge=np.where(static & np.isclose(pos[:,1],self.o.shift[1]-3.4) & (self.m.geom_size[:,0]>2.9))[0]
        back=np.where(static & np.isclose(pos[:,0],self.o.shift[0]+3.65))[0]
        self.interior=np.union1d(self.viewonly,edge)
        self.exit_view=np.union1d(self.interior,back)
        self.inset_left=self.startpos[1]<self.o.shift[1]+.25
        self.source=None
    def motion(self):
        r,p,e=self.r,self.p,self.eye
        r.source=self.source
        yield from scan(e)
        self.state='drive'
        r.tracking=e.steer
        nav,delta=yield from route_to(r,LANE)
        if max(abs(delta))>.022:raise ValueError('alignment')
        p.layout=e.frame0
        r.sense=e.near
        r.command=lambda t:control(r,t)
        r.wait=0
        self.state='reach'
        checks={6300,7500,7700,7900,8100,14500,18800,22200,28000}
        while not p.done:
            r.advance(1)
            if not p.failure:
                if p.count in range(3550,5451,100):e.correct()
                if p.count==5450 and len(self.log['servo'])<3:raise ValueError('lost tip')
                if p.count in checks:inspect_rgb(r,p.count,self.log,'normal',None)
            yield
    def advance(self,n):
        if self.paused or self.p.done:return
        if self.wait>0:
            self.wait-=n
            return
        try:
            for _ in range(round(n*self.factor)):
                next(self.path)
                if self.p.done:break
        except StopIteration:
            if not self.p.done:self.p.failure='任务已停止'
        except ValueError as exc:
            self.p.failure={'alignment':'未能对正门框','lost tip':'握点跟踪中断','no reliable YOLO lever':'未检测到下压把手','visual target lost':'跟踪目标丢失','depth disagreement':'多视角深度不一致'}.get(str(exc),'仿真保护已触发')
            self.p.success=False
            print('interrupted',self.seed,exc,flush=True)
    def handle(self,msg):
        self.last_msg=time.monotonic()
        if msg=='pause':self.paused=True
        if msg=='play':self.paused=False
        if msg in ('normal','slow','fast'):self.factor={'normal':1.,'slow':.5,'fast':2.}[msg]
    def data(self):
        r,p,e=self.r,self.p,self.eye
        row=r.data()
        t=p.count/1000
        stage=0 if self.state=='scan' else 1 if self.state=='drive' else 2 if t<3.5 else 3 if t<7 else 4 if t<10.7 else 5 if t<20 else 6 if t<22.6 else 7
        note=['摆臂搜索','驶向目标门','定位握点','视觉伺服' if t<5.45 else '接近把手' if t<6.4 else '夹持把手','下压解锁' if t<8.2 else '推开门缝','协同推门','撑门通过','收臂回锁'][stage]
        if p.success:stage=8
        if not p.done:row['note']=note
        if self.state!='scan':
            row['slot']=int(np.round(e.frame0.offset[1]/PITCH))
        if e.snap is not None:
            row.update(depth=round(e.snap[3],3),confidence=round(e.snap[2]*100,1),age=round(self.d.time-e.stamp,2))
        if row['xyz'] and p.layout:
            row['xyz']=(1000*(r.vision.position+p.layout.offset)).round(1).tolist()
        if self.state!='reach':row['rear']=None
        s=self.log['servo']
        row.update(t=round(self.d.time,2),local=t,seq=stage,seed=self.seed,reads=e.reads,scans=e.scan_count,
          servo=len(s),err=round(math.hypot(*s[-1][1:3]),1) if s else None,
          pause=self.paused,rate=self.factor)
        return row

    def camera(self,choice,cam,opt):
        t=self.p.count*.001
        idx=int(choice) if choice!='auto' else (0 if t<4.65 else 2 if t<10.7 else 0 if t<16.3 else 4 if t<20.5 else 1)
        cam.type=mj.mjtCamera.mjCAMERA_FREE
        x,y=self.d.qpos[:2]
        dx,dy=self.o.shift
        ax,ay=HX+dx,.25+self.o.slot*PITCH+dy
        opt.geomgroup[3]=opt.geomgroup[5]=0
        opt.geomgroup[4]=1
        if idx==0 and self.state!='reach':
            k=smooth((x-self.startpos[0])/max(.1,-.78+dx-self.startpos[0]))
            cam.lookat[:]=[.55*x+.45*ax,(.25+dy)*(1-k)+k*(y+.06),.62+.09*k]
            cam.distance=6.55-2.50*k
            cam.azimuth=3+24*k
            cam.elevation=-13-4*k
        elif idx==0:
            cam.lookat[:]=[.55*x+.45*ax,y+.06,.71+.16*smooth(t/3.4)]
            cam.distance=4.05-.60*smooth(t/3.4)
            cam.azimuth=27+16*smooth(t/3.4)
            cam.elevation=-17
        elif idx==2:
            cam.lookat[:]=self.d.site('grasp').xpos+[-.022,0,.008]
            cam.distance,cam.azimuth,cam.elevation=.62,37,-9
        elif idx==1:
            cam.lookat[:]=[max(ax+.48,.62*x+.38*ax),ay,.86]
            cam.distance,cam.azimuth,cam.elevation=4.10,128,-19
        else:
            cam.lookat[:]=[(x+ax)*.5,(ay+y)*.5,.42]
            cam.distance,cam.azimuth,cam.elevation=max(3.9,abs(x-ax)*1.32),90,-82
        return idx
    def render(self,renderer,cam,opt,idx,w,h):
        e=self.eye
        if idx==3 or (idx==5 and not e.snap):
            rgb=upright(capture(self.source,self.d))
            # Show the complete portrait wrist frame, without rotating the world view.
            out=np.full((h,w,3),(8,15,21),dtype='uint8')
            n=round(h*.6)
            out[:,(w-n)//2:(w-n)//2+n]=cv2.resize(rgb,(n,h),interpolation=cv2.INTER_AREA)
            return out
        # Hide overhead light strips only in spectator views.
        groups=self.m.geom_group
        hidden=self.exit_view if idx==1 else self.interior
        restore=groups[hidden].copy()
        groups[hidden]=5
        try:renderer.update_scene(self.d,camera=cam,scene_option=opt)
        finally:groups[hidden]=restore
        pix=renderer.render()
        if not e.snap or (idx!=5 and (idx!=0 or self.p.count>=4650)):return pix
        img,(x,y,b,a),prob,depth,org,T=e.snap
        W,H=(w,h) if idx==5 else (int(w*.30),int(h*.297))
        s=min(W/max(96,b*1.55),H/max(54,a*2.45))
        ox=W*.5-s*(x+b*.5)
        oy=H*.55-s*(y+a*.5)
        out=cv2.warpAffine(img,np.array([[s,0,ox],[0,s,oy]]),(W,H),borderValue=(12,23,31))
        def pt(u,v):return round(s*u+ox),round(s*v+oy)
        mint=(79,255,198)
        a0=max(1,round(W/345))
        cv2.rectangle(out,pt(x-1,y-1),pt(x+b+1,y+a+1),mint,2*a0,cv2.LINE_AA)
        if self.r.vision.position is not None:
            u,v,z=T@(self.r.vision.position+e.frame0.offset-org)
            for size,color in [(4,(0,12,24)),(2,(255,255,255))]:
                cv2.drawMarker(out,pt(360+F*u/z,480+F*v/z),color,cv2.MARKER_CROSS,24*a0,size*a0,cv2.LINE_AA)
        cv2.rectangle(out,(0,0),(W,int(W*.094)),(9,26,34),-1)
        tag='YOLO  /  LEVER    %.2f m'%depth
        cv2.putText(out,tag,(round(.035*W),round(.067*W)),cv2.FONT_HERSHEY_SIMPLEX,W/615,mint,a0,cv2.LINE_AA)
        cv2.rectangle(out,(0,0),(W-1,H-1),mint,a0*2)
        if idx==5:return out
        theta=math.radians(cam.azimuth)
        a,b,z=cam.lookat
        side=(self.d.qpos[0]-a)*math.sin(theta)-(self.d.qpos[1]-b)*math.cos(theta)
        if abs(side)>.17:self.inset_left=side>0
        x0=int(w*.022) if self.inset_left else w-W-int(w*.022)
        y0=h-H-int(h*.032)
        pix[y0:y0+H,x0:x0+W]=out
        return pix
