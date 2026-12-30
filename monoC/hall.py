"""Three door bays; only the lever door is articulated. Search does not receive its index."""
from navigate import *
from camera_fixture import Fixture,place,capture
from image_features import masks,upright
from build import deco
from types import SimpleNamespace
import cv2
PITCH=1.55

class Hall(Fixture):
    def __init__(self,opt):
        super().__init__('none' if opt.case=='absent' else 'lever')
        self.o=opt
    def place(self,w,dog,key):
        super().place(w,dog,key)
        o=self.o
        off=o.slot*PITCH
        for e in list(w):
            if e.tag in ('geom','body') and e.get('name') not in ('ground','base_link') and e.get('pos'):
                pos=np.fromstring(e.get('pos'),sep=' ')
                pos[1]+=off
                e.set('pos',vec(pos))
        for side in (-1,1):
            box(w,[HX,side*3.55,1.14],[.039,1.1,1.14],'ivory')
            box(w,[-.8,side*3.4,1.2],[3.2,.055,1.2],'alloy')
            box(w,[3.65,side*1.84,1.15],[.05,2.,1.15],'ivory')
        kinds=['knob','bar'][::o.order]
        for slot in (-1,0,1):
            if slot==o.slot:continue
            y=.25+slot*PITCH
            box(w,[HX,y,1.12],[.049,.77,1.12],'ivory')
            box(w,[HX-.056,y,1.075],[.006,.505,1.075],'graphite')
            box(w,[HX-.068,y,1.046],[.006,.45,1.033],'jade')
            for z in [.53,1.55]:
                box(w,[HX-.075,y,z],[.002,.4,.43],'inset')
            if kinds.pop()=='knob':
                deco(w,'sphere',[HX-.12,y-.34,1.02],[.04],'brass')
            else:
                deco(w,'capsule',[HX-.115,y,1.0],[.024,.27],'brass',quat=[.70710678,.70710678,0,0])
            for j in [-1,1]:
                shape(w,'box',[HX-.072,y+j*.47,1.06],[.018,.018,1.06],'graphite')
        # Physical obstacles on the approach margins and beyond the threshold.
        for i,side in enumerate([-1,1]):
            y=off+LANE+side*o.margin
            x=-1.73+side*.35
            shape(w,'box',[x,y,.35],[.29,.18,.35],'alloy',name='locker'+str(i))
            for h in [.21,.46,.65]:box(w,[x-.296,y,h],[.008,.13,.012],'brass')
            shape(w,'cylinder',[2.14,off+LANE+side*.99,.36],[.17,.36],'graphite',name='bin'+str(i))
            deco(w,'cylinder',[2.14,off+LANE+side*.99,.73],[.175,.015],'orange')
            box(w,[HX-.08,off+.25+side*.64,1.53],[.009,.082,.17],'brass')
        for i in range(4):
            box(w,[-2.7+i*1.43,.22,2.68],[.06,2.6,.02],'ivory')
        for light in w.findall('light'):
            if light.get('diffuse'):
                rgb=np.fromstring(light.get('diffuse'),sep=' ')
                light.set('diffuse',vec(rgb*o.light))

def config(seed,case='normal'):
    rng=np.random.default_rng(seed+46801)
    u=rng.uniform
    o=SimpleNamespace(seed=seed,slot=int(rng.integers(-1,2)),order=int(rng.choice([-1,1])),
        grip=[u(-.016,.018),u(.988,1.057),u(.056,.064)],margin=u(.94,1.14),
        x=u(-3.12,-2.75),lateral=u(-.32,.32),yaw=u(-.16,.16),light=u(.86,1.10),case=case)
    if seed%2:
        o.x=u(-4.24,-3.92)
        o.lateral=(-o.slot if o.slot else int(rng.choice([-1,1])))*u(.86,1.12)
        o.margin=u(1.24,1.38)
    return o

def prepare(o):
    r=CameraDoor.__new__(CameraDoor)
    r.m,r.d=mobile(Hall(o))
    r.index=0
    r.filter=None
    r.reset()
    place(r.m,*o.grip)
    spawn(r,o.x,LANE+o.slot*PITCH+o.lateral,o.yaw)
    return r

def acquire(r):
    raw=capture(r.source,r.d)
    if raw.shape[1]==1200:raw=raw[:,120:1080].copy()
    cam=r.d.cam('wrist')
    rot=cam.xmat.reshape(3,3)
    T=np.stack([rot[:,1],rot[:,0],-rot[:,2]])
    return raw,cam.xpos.copy(),T

def observe(raw,orig,T):
    # Project the single RGB view onto the known front-wall plane.
    # The three bays are known, their hardware assignments are not.
    f=360/math.tan(math.radians(46.5))
    src=[]
    for u,v in [(0,0),(960,0),(960,400),(0,400)]:
        xyz=np.array([HX-.075,3.0-u/160.,2.35-v/160.])
        a,b,z=T@(xyz-orig)
        src.append([360+f*a/z,480+f*b/z])
    coords=np.float32([[0,0],[960,0],[960,400],[0,400]])
    H=cv2.getPerspectiveTransform(np.float32(src),coords)
    img=cv2.warpPerspective(upright(raw),H,(960,400))
    gold,teal=masks(img)
    n,l,stats,centroids=cv2.connectedComponentsWithStats(gold,8)
    found=[]
    for x,y,w,h,count in stats[1:].tolist():
        Y=3-(x+w/2)/160
        Z=2.35-(y+h/2)/160
        slot=round((Y-.25)/PITCH)
        dy=Y-(slot*PITCH+.25)
        if slot not in (-1,0,1) or not .78<Z<1.25 or abs(dy)>.44 or count<26:continue
        c=round((3-slot*PITCH-.25)*160)
        coverage=np.mean(teal[75:288,c-54:c+54]>0)
        if coverage<.40:continue
        if 20<=w<=42 and 4<=h<=19 and 1.55<w/h<6.5:label='lever'
        elif 7<=w<=18 and 6<=h<=20 and .58<w/h<1.55:label='knob'
        elif 64<=w<=115 and h<=20:label='bar'
        else:label='other'
        found.append((slot,label,w,h,round(float(coverage),2)))
    return found

def search(r,o,debug=False,save=None):
    # Three physical arm poses in one continuous simulation.
    p=r.p
    angle=0
    views=[]
    for k,target in enumerate([.58,-.58,.20,-.20,0.]):
        for i in range(1330):
            r.d.ctrl[p.arm[0]]=angle+(target-angle)*smooth(i/1140)
            drive(r,0.,0.)
        angle=target
        raw,pos,T=acquire(r)
        if o.case=='blind':raw[:]=0
        if save:cv2.imwrite(str(save/('scan%d.jpg'%k)),upright(raw)[:,:,::-1])
        v=observe(raw,pos,T)
        if debug:print(k,v)
        views.append(v)
    votes={s:sum(any(z[0]==s and z[1]=='lever' for z in v) for v in views) for s in [-1,0,1]}
    win=[s for s,c in votes.items() if c>=2]
    return (win[0] if len(win)==1 else None),views

if __name__=='__main__':
    for n in range(5):
        o=config(n)
        print(n,o.slot,o.order)
        r=prepare(o)
        with mj.Renderer(r.m,height=720,width=960,max_geom=2500) as r.source:
            print('selected',search(r,o,True)[0])
