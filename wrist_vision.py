"""Monocular RGB + calibrated optical poses, no simulator imports or scene references."""
from pathlib import Path
import numpy as np
import cv2,onnxruntime as ort
from scipy.optimize import least_squares
from image_features import upright,proposals,feature,door_feature
cfg=ort.SessionOptions()
cfg.intra_op_num_threads=cfg.inter_op_num_threads=1
MODEL=ort.InferenceSession(str(Path(__file__).with_name('wrist32.onnx')),sess_options=cfg,providers=['CPUExecutionProvider'])
TYPES=('lever','knob','bar','background')

def infer(rgb):
    pic=upright(rgb)
    objs,door=proposals(pic)
    inputs=np.stack([feature(c) for _,c in objs]) if objs else np.zeros((1,579),np.float32)
    scores,doorprob=MODEL.run(None,{'shape':inputs,'state':door_feature(door)[None,:]})
    candidates=[]
    for (rect,cut),s in zip(objs,scores):
        i=int(np.argmax(s))
        if i==3 or s[i]<.85:continue
        candidates.append((TYPES[i],float(s[i]),rect,cut))
    best=max(candidates,key=lambda c:c[1]) if candidates else None
    return pic,best,float(doorprob[0,0])

def shaft(rect,cut):
    x,y,w,h=rect
    # The lever extends leftwards in the upright camera. Fit just the straight shank.
    if w<34 or not 1.7<w/h<5.0:return
    u=np.arange(round(w*.10),round(w*.55))
    region=cut[:,u]>0
    top=region.argmax(0)
    bot=h-1-region[::-1].argmax(0)
    thickness=bot-top+1
    med=np.median(thickness)
    good=(abs(thickness-med)<=max(med*.18,1.1))
    if med<3 or good.sum()<.7*len(u) or not .055<med/w<.19:return
    vu=(bot+top+1)*.5+y
    a,b=np.polyfit(u[good]+.5,vu[good],1)
    if abs(a)>.22 or np.std((a*(u+.5)+b-vu)[good])>.9:return
    # Tip on the end cap and a second centerline sample.
    uu=med*.5
    return np.array([x,b+a*uu,med,a,b+a*w*.45,w*.45])

def locate(samples):
    # Fit the envelope of the rounded tip and the centerline from calibrated views.
    origins=np.stack([s[0] for s in samples])
    rows=np.stack([s[1] for s in samples])
    focal=np.array([s[2] for s in samples])
    obs=np.stack([s[3] for s in samples])
    radius=.009
    dirs=np.stack([(obs[:,0]+obs[:,2]/2-360)/focal,(obs[:,1]-480)/focal,np.ones(len(samples))],axis=1)
    rays=np.einsum('nji,nj->ni',rows,dirs)
    rays/=np.linalg.norm(rays,axis=1)[:,None]
    q=np.eye(3)[None]-rays[:,:,None]*rays[:,None,:]
    p=np.linalg.solve(q.sum(0),np.einsum('nij,nj->i',q,origins))
    def residual(p):
        U,V,Z=np.einsum('nij,nj->ni',rows,p[:3]-origins).T
        z2=np.maximum(Z*Z-radius**2,1.e-6)
        u0=360+focal*(U*Z-radius*np.sqrt(z2+U*U))/z2
        center=480+focal*V/Z
        axis=rows@np.array([0.,-np.cos(p[3]),np.sin(p[3])])
        slope=(axis[:,1]*Z-V*axis[:,2])/(axis[:,0]*Z-U*axis[:,2])
        v2=center+(obs[:,0]+obs[:,5]-(360+focal*U/Z))*slope
        return np.stack([u0-obs[:,0],center-obs[:,1],v2-obs[:,4]],axis=1)
    sol=least_squares(lambda v:residual(v).ravel(),np.r_[p,0.],loss='soft_l1',f_scale=.55,max_nfev=40)
    errors=residual(sol.x)
    rms=float(np.sqrt(np.mean(errors**2)))
    axis=np.array([0.,-np.cos(sol.x[3]),np.sin(sol.x[3])])
    # Known tool: 148 mm spindle-to-end, grasp centered 100 mm from spindle.
    target=sol.x[:3]+.048*axis
    if not sol.success or not np.isfinite(target).all() or np.min((np.einsum('nij,nj->ni',rows,sol.x[:3]-origins))[:,2])<.10:return None
    return target,rms,float(np.rad2deg(sol.x[3]))

def center_fit(obs,kind):
    # Non-actuated fixtures. Triangulate the silhouette center. The bar has
    # asymmetric end mounts, so its estimate is only an approximate center.
    origins=np.stack([s[0] for s in obs])
    rows=np.stack([s[1] for s in obs])
    f=np.array([s[2] for s in obs])
    uv=np.stack([s[3] for s in obs])-[360,480]
    rays=np.einsum('nji,nj->ni',rows,np.c_[uv/f[:,None],np.ones(len(f))])
    rays/=np.linalg.norm(rays,axis=1)[:,None]
    q=np.eye(3)[None]-rays[:,:,None]*rays[:,None,:]
    pt=np.linalg.lstsq(q.sum(0),np.einsum('nij,nj->i',q,origins),rcond=None)[0]
    def res(p):
        u,v,z=np.einsum('nij,nj->ni',rows,p-origins).T
        factor=f*z/np.maximum(z**2-(.037**2 if kind=='knob' else 0),1.e-6)
        return (np.stack([u*factor,v*factor],axis=1)-uv).ravel()
    sol=least_squares(res,pt,loss='soft_l1')
    if sol.success and np.isfinite(sol.x).all() and np.min((rows@(sol.x-origins)[:,:,None])[:,2,0])>.1:
        return sol.x,float(np.sqrt(np.mean(res(sol.x)**2)))

class Vision:
    def __init__(self):
        self.samples=[]
        self.other={'knob':[],'bar':[]}
        self.approx=None
        self.doors=[]
        self.types=[]
        self.kind='unknown'
        self.state='unknown'
        self.position=None
        self.angle=0.
        self.rms=None
        self.picture=None
        self.best=None
        self.version=0
        self.score=0.
        self.locked=False
        self.err=''

    def read(self,rgb,origin,orientation,fovy,early):
        if rgb.shape!=(720,960,3):raise ValueError('腕部画面尺寸错误')
        pic,best,prob=infer(rgb)
        if early:
            self.doors.append(prob)
            if len(self.doors)>=3:
                vote=float(np.mean(self.doors))
                self.state='closed' if vote>.9 else 'open' if vote<.1 else 'unknown'
        if best:
            label,score,rect,mask=best
            self.types.append(label)
            self.kind=max(set(self.types),key=self.types.count)
            self.score=score
            measurement=shaft(rect,mask) if label=='lever' else None
            if label in self.other and not self.samples:
                x,y,w,h=rect
                f=360/np.tan(np.deg2rad(fovy)/2.)
                R=orientation.reshape(3,3)
                transform=np.stack([R[:,1],R[:,0],-R[:,2]])
                seq=self.other[label]
                seq.append((origin.copy(),transform,f,np.array([x+w*.5,y+h*.5])))
                if len(seq)>=6 and np.linalg.norm(seq[0][0]-origin)>.24:
                    self.approx=center_fit(seq,label)
            if measurement is not None:
                f=360/np.tan(np.deg2rad(fovy)/2.)
                R=orientation.reshape(3,3)
                transform=np.stack([R[:,1],R[:,0],-R[:,2]])
                self.samples.append((origin.copy(),transform,f,measurement))
                if len(self.samples)>=6 and np.linalg.norm(self.samples[0][0]-origin)>.24:
                    answer=locate(self.samples)
                    if answer is not None:self.position,self.rms,self.angle=answer
            if measurement is not None or self.picture is None or not self.samples:
                self.picture=pic.copy()
                self.best=(label,rect,measurement)
                self.version+=1
        elif not self.samples and not self.types:
            self.picture=pic.copy()
            self.best=None
            self.version+=1

    def confirm(self):
        if self.state!='closed': self.err='门未确认闭合'
        elif self.kind in ('bar','knob'): self.err='此类型未启用下压动作'
        elif len(self.samples)<9 or not self.types or self.types.count('lever')/len(self.types)<.90:self.err='缺少稳定的下压式把手观测'
        elif np.linalg.norm(self.samples[0][0]-self.samples[-1][0])<.42:self.err='观测基线不足'
        elif self.position is None or self.rms>.78 or abs(self.angle)>3.5:self.err='重投影误差或姿态异常'
        else:
            part=locate(self.samples[::2])
            if part is None or np.linalg.norm(part[0]-self.position)>.004:self.err='多视角结果不一致'
        self.locked=not bool(self.err)
        return self.locked

