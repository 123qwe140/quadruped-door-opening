import cv2,numpy as np
from image_features import masks
SIZE=128
F=360/np.tan(np.deg2rad(46.5))
def regions(pic,rng=None):
    gold,_=masks(pic)
    _,lab,rs,_=cv2.connectedComponentsWithStats(gold,8)
    H,W=gold.shape
    out=[]
    for i,(x,y,w,h,a) in enumerate(rs[1:].tolist(),1):
        if a<16 or min(w,h)<2 or x<=1 or y<=1 or x+w>=W-1 or y+h>=H-1:continue
        if max(w,h)>420 or w<5:continue
        cx,cy=x+w*.5,y+h*.5
        side=max(54,2.65*max(w,h))
        if rng is not None:
            side*=rng.uniform(.85,1.22)
            cx+=rng.uniform(-.12,.12)*side
            cy+=rng.uniform(-.12,.12)*side
        s=SIZE/side
        mat=np.array([[s,0.,SIZE/2-cx*s],[0.,s,SIZE/2-cy*s]])
        tile=cv2.warpAffine(pic,mat,(SIZE,SIZE))
        rect=(x,y,w,h)
        box=np.array([.5+(x+w/2-cx)/side,.5+(y+h/2-cy)/side,w/side,h/side])
        # Make narrow objects span more than one row of the finest detection head.
        if w>5*h:
            tile=cv2.warpAffine(tile,np.array([[1.,0.,0.],[0.,2.6,-1.6*SIZE/2]]),(SIZE,SIZE))
            box[1]=.5+2.6*(box[1]-.5)
            box[3]*=2.6
        out.append((tile,rect,box,(lab[y:y+h,x:x+w]==i).astype('uint8')*255))
    return out

def depth_vector(rect,mask):
    x,y,w,h=rect
    u=(x+.5*w-360)/F
    v=(y+.5*h-480)/F
    thumb=cv2.resize(mask,(12,6),interpolation=cv2.INTER_AREA).astype('f')/255.
    return np.r_[u,v,u*u,v*v,h/w,np.log(w/50),np.log(h/20),thumb.ravel()].astype('f')
