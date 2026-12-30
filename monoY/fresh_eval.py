"""One RGB proposal tile per connected component. No simulator imports."""
from pathlib import Path
from patches import *
import onnxruntime as ort
ROOT=Path(__file__).resolve().parent
cfg=ort.SessionOptions()
cfg.intra_op_num_threads=cfg.inter_op_num_threads=1
net=ort.InferenceSession(str(ROOT/'bay3.onnx'),cfg,providers=['CPUExecutionProvider'])
with np.load(ROOT/'metric.npz') as f:weights=list(f.values())
def distance(v,w):
    a,b,c,d,e,f=weights
    silu=lambda x:x/(1+np.exp(-x))
    h=silu(silu(v@a.T+b)@c.T+d)
    return float(np.exp((h@e.T+f)[0])*F*.18/w)
def yolo(tiles):
    raw=net.run(None,{'rgb':np.stack(tiles).transpose(0,3,1,2).astype('f')/255})[0]
    ret=[]
    for out in raw:
        cls,at=np.unravel_index(out[4:].argmax(),out[4:].shape)
        ret.append((int(cls),float(out[4+cls,at]),out[:4,at]/SIZE))
    return ret

def perceive(pic):
    det=[]
    patches=regions(pic)
    if not patches:return []
    for (_,rect,box,mask),(k,conf,pred) in zip(patches,yolo([a[0] for a in patches])):
        if conf<.45 or max(abs(pred[:2]-box[:2]))>.14:continue
        x,y,w,h=rect
        depth=distance(depth_vector(rect,mask),w) if k==0 else 0.
        det.append((k,conf,rect,depth,mask))
    return det
if __name__=='__main__':
    data=[np.load(ROOT/'tiles'/('%02d.npz'%i)) for i in range(100,112)]
    img,c,b,X,Z,W=[np.concatenate([f[k] for f in data]) for k in data[0].files]
    pred=sum([yolo(img[i:i+24]) for i in range(0,len(img),24)],[])
    confusion=np.zeros((4,4),int)
    errs=[]
    for i,(k,p,bx) in enumerate(pred):
        if p<.45 or max(abs(bx[:2]-b[i,:2]))>.14:k=-1
        confusion[c[i]+1,k+1]+=1
        if c[i]==0:errs.append(abs(distance(X[i],W[i])/Z[i]-1))
    print(confusion,confusion.trace(),len(c),'depth',len(errs),np.mean(errs),np.percentile(errs,95))
