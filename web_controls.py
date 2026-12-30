import time,math,re
from pathlib import Path
import numpy as np
from pendant import Pendant,READY
from passage import aim

class Controls:
    def __init__(self,l):
        self.l=l
        self.p=Pendant(l,Path(__file__).resolve().parent/'results'/'web-practice')
        self.reset('home')

    def reset(self,mode):
        l=self.l
        l.reset()
        self.p.reset(l)
        self.pending=False
        self.drive=''
        self.until=0
        self.paused=False
        self.tip=''
        self.pre=False
        self.travel=0
        self.last_msg=time.monotonic()
        if mode in ('practice','restart'):
            l.begin(teach=mode=='practice')

    def say(self,msg):
        self.tip=msg
        self.tip_until=time.monotonic()+3.5

    def zero(self):
        self.drive=''
        self.until=0

    def handle(self,msg):
        l,p=self.l,self.p
        self.last_msg=time.monotonic()
        if msg in ('home','restart','practice'):
            self.reset(msg)
            return
        if msg=='restore' and l.park_checkpoint is not None:
            p.execute(l,'reset')
            self.paused=False
            self.pre=False
            self.travel=0
            self.tip=''
            return
        if msg=='brake':
            self.zero()
            return
        if msg=='pause':
            self.zero()
            self.paused=True
            return
        if msg=='play':
            self.paused=False
            return
        if self.paused or l.paused: return
        if msg=='halt':
            self.zero()
            self.pending=False
            if l.mode in ('parked','free'):
                p.hold(l.d)
                self.pre=False
                self.say('已停止调节')
            else: l.fail('已中止，请复位')
            return
        if msg=='dock' and l.mode=='free':
            self.zero()
            self.pending=True
            self.tip=''
            for i,v in enumerate(READY): p.set(i,v)
            return
        if self.pending or l.mode not in ('parked','free'): return
        if msg in ('w','s','a','d') and l.mode=='free':
            self.drive=msg
            self.until=time.monotonic()+0.38
            return
        if l.mode=='free' and (self.drive or not self.still()):
            self.say('请松开方向键，等底盘停稳')
            return
        if msg=='pre' and l.mode=='parked':
            if l.touches or not p.ready(l.d):
                self.say('请先恢复驻车，再摆预抓姿态')
                return
            a=l.d.body('base_link').xmat.reshape(3,3)
            target=a.T@(l.target-l.d.body('arm_link2').xpos)
            target[0]-=.104
            try: q=np.degrees(aim(*target))
            except ValueError:
                self.say('目标超出臂展')
                return
            if np.any(q<p.limits[:6,0]) or np.any(q>p.limits[:6,1]):
                self.say('预抓超出关节限位')
                return
            for i,v in enumerate(q): p.set(i,v)
            self.pre=True
            self.travel=0
            self.tip=''
            return
        if msg=='ready' and l.mode=='free':
            for i,v in enumerate(READY): p.set(i,v)
            self.tip=''
            return
        if re.fullmatch(r'(set|add):[0-6]:-?[0-9]{1,3}(\.[0-9]{1,4})?',msg):
            op,i,v=msg.split(':')
            i=int(i)
            value=float(v)+(p.goal[i] if op=='add' else 0)
            if not p.limits[i,0]-.001<=value<=p.limits[i,1]+.001:
                self.say('已到关节或夹爪限位')
                return
            p.set(i,value)
            if i<6:self.pre=False
            self.tip=''
            return
        if re.fullmatch(r'jog:[0-2]:-?(1|5|10)',msg):
            _,axis,delta=msg.split(':')
            delta=int(delta)
            p.xyz.step=abs(delta)
            p.execute(l,'jog'+axis+('+' if delta>0 else '-'))
            if '已更新' in p.teach.message:
                if axis=='0':self.travel+=delta
                else:self.pre=False
                self.tip=''
            else: self.say(p.teach.message)
            return
        if msg=='insert' and l.mode=='parked' and self.pre and self.travel==0:
            if not self.at_goal() or p.actual(l.d)[6]<40:
                self.say('请先张开夹爪，等待预抓到位')
                return
            before=p.goal.copy()
            for _ in range(12):
                p.xyz.step=10
                p.execute(l,'jog0+')
                if '已更新' not in p.teach.message:
                    for i,v in enumerate(before):p.set(i,v)
                    self.say(p.teach.message)
                    return
            self.travel=120
            self.tip=''

    def still(self):
        return abs(self.l.speed)<.001 and np.linalg.norm(self.l.d.qvel[:6])<.018

    def at_goal(self):
        p=self.p
        return bool(np.max(abs(p.actual(self.l.d)[:6]-p.goal[:6]))<.2 and np.max(abs(p.command-p.target))<1e-5)

    def advance(self,n):
        l,p=self.l,self.p
        if time.monotonic()>=self.until: self.zero()
        for _ in range(n):
            if self.paused or l.paused: break
            if l.mode=='free':
                if self.pending and self.still() and p.ready(l.d):
                    self.pending=False
                    l.begin(teach=True)
                else:
                    p.command+=np.clip(p.target-p.command,-p.speed,p.speed)
                    l.d.ctrl[p.ids]=p.command
                    l.step({'w':.8,'s':-.8}.get(self.drive,0),{'a':.27,'d':-.27}.get(self.drive,0))
                    continue
            if l.mode=='parked':
                p.advance(l)
            else:
                l.step()
                if l.mode=='parked':
                    p.reset(l)
                    self.tip=''

    def data(self):
        l,p=self.l,self.p
        goal=p.goal if l.mode in ('free','parked') else p.actual(l.d)
        confirmed=l.mode=='parked' and p.teach.confirmed()
        note=l.status
        if l.mode=='free':note='准备停靠' if self.pending else ('手动驾驶' if self.drive else '自由控制')
        if l.mode=='parked':
            note='驻车 · 可调节' if self.at_goal() else '机械臂调节中'
            if l.touches:note='双指夹持稳定' if confirmed else ('双指接触中' if len(l.touches)==2 else '单指接触')
        if self.paused:note='已暂停'
        if l.reason:note=l.reason
        tip=self.tip if self.tip and time.monotonic()<self.tip_until else ''
        return dict(note=note,pause=self.paused,goal=goal.round(2).tolist(),actual=p.actual(l.d).round(2).tolist(),
            checkpoint=l.park_checkpoint is not None,ready=bool(p.ready(l.d)),pending=self.pending,settled=self.at_goal(),
            pre=self.pre,travel=self.travel,tip=tip,held=bool(confirmed or l.mode=='hold'),
            yaw=round(math.degrees(l.p.pose(l.d)[2]),1),dist=round(-float(l.d.qpos[0]),3))

