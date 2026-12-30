"""Image-only proposals and subpixel measurements in the upright wrist view."""
import numpy as np
import cv2
cv2.setNumThreads(1)

def upright(rgb):
    return cv2.rotate(rgb,cv2.ROTATE_90_CLOCKWISE)

def masks(rgb):
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    gold=cv2.inRange(hsv,(5,85,55),(35,255,255))
    teal=cv2.inRange(hsv,(75,110,12),(106,255,235))
    return gold,teal

def proposals(rgb):
    mask,door=masks(rgb)
    h,w=mask.shape
    area,hits,rects,_=cv2.connectedComponentsWithStats(mask,8)
    valid=[]
    for i,(x,y,b,a,n) in enumerate(rects[1:],1):
        if n<40 or b<8 or a<3 or x<=1 or x+b>=w-1 or y<=1 or y+a>=h-1: continue
        cut=(hits[y:y+a,x:x+b]==i).astype(np.uint8)*255
        valid.append(((int(x),int(y),int(b),int(a)),cut))
    return valid,door

def feature(cut):
    h,w=cut.shape
    s=max(h,w)
    thumb=np.zeros((24,24),np.float32)
    a,b=max(1,round(24*h/s)),max(1,round(24*w/s))
    thumb[(24-a)//2:(24-a)//2+a,(24-b)//2:(24-b)//2+b]=cv2.resize(cut,(b,a),interpolation=cv2.INTER_AREA)/255.
    return np.r_[thumb.reshape(-1),[2*h/s,2*w/s,2*cut.mean()/255]].astype(np.float32)

def door_feature(door):
    return cv2.resize(door,(24,24),interpolation=cv2.INTER_AREA).reshape(-1).astype(np.float32)/255.

