"""Train on rendered views only. Test poses have a separate random seed."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MUJOCO_GL']='egl'
from camera_fixture import *
from image_features import *
from pathlib import Path
import json,onnx
from onnx import helper as H,TensorProto as T,numpy_helper
from scipy.optimize import minimize
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'/'vision32'
labels=['lever','knob','bar','background']
def sample(seed,count):
    rng=np.random.default_rng(seed)
    crops=[];kinds=[];doors=[];states=[]
    for i,kind in enumerate(['lever','knob','bar','none']):
        m,d=mobile(Fixture(kind))
        with mj.Renderer(m,width=960,height=720,max_geom=2500) as renderer:
            for j in range(count):
                side=rng.uniform(-.023,.023)
                height=rng.uniform(.96,1.08)
                place(m,side,height,rng.uniform(.054,.066))
                d.qpos[0]=rng.uniform(-.78,-.49) if j%3!=2 else rng.uniform(-.51,-.06)
                d.qpos[1]=.165+rng.uniform(-.003,.003)
                d.qpos[-2]=0 if j%3 else np.deg2rad(rng.uniform(7,86))
                mj.mj_forward(m,d)
                rgb=upright(capture(renderer,d))
                rgb=cv2.convertScaleAbs(rgb,alpha=rng.uniform(.79,1.13),beta=float(rng.uniform(-3,3)))
                items,door=proposals(rgb)
                if j%3!=2:
                    doors.append(door_feature(door))
                    states.append(int(j%3==0))
                if j%3==0:continue
                # Training-only projected spindle for assigning candidate labels.
                c=d.cam('wrist')
                v=c.xmat.reshape(3,3).T@(d.body('lever').xpos-c.xpos)
                u,w0=np.array([v[1],v[0]])*(-360/math.tan(math.radians(46.5))/v[2])+[360,480]
                for (x,y,b,a),cut in items:
                    label=i if kind!='none' and x-6<u<x+b+6 and y-6<w0<y+a+6 else 3
                    crops.append(feature(cut));kinds.append(label)
        print(seed,kind,len(crops),len(doors),flush=True)
    return [(np.array(crops),np.array(kinds)),(np.array(doors),np.array(states))]

def fit(xx,y,k):
    x=np.column_stack([xx,np.ones(len(y))*5])
    one=np.eye(k)[y]
    def cost(a):
        s=x@a.reshape(-1,k)
        s-=s.max(1,keepdims=True)
        out=np.exp(s);out/=out.sum(1,keepdims=True)
        return -np.sum(one*np.log(out+1e-15))+.01*a@a,(x.T@(out-one)).ravel()+.02*a
    m=minimize(cost,np.zeros(x.shape[1]*k),method='L-BFGS-B',jac=True,options={'maxiter':220}).x.reshape(-1,k)
    return m[:-1].astype('f'),(m[-1]*5).astype('f')

if __name__=='__main__':
    tr=sample(311,156)
    test=sample(9007,54)
    inputs=[];outputs=[];nodes=[];weights=[];summary={}
    for name,k,(x,y),(u,v) in zip(['shape','state'],[4,2],tr,test):
        a,b=fit(x,y,k)
        pred=(u@a+b).argmax(1)
        confusion=np.zeros((k,k),int)
        np.add.at(confusion,(v,pred),1)
        summary[name]=dict(train=len(y),test=len(v),correct=int((pred==v).sum()),confusion=confusion.tolist())
        print(name,summary[name],flush=True)
        inputs.append(H.make_tensor_value_info(name,T.FLOAT,[None,x.shape[1]]))
        outputs.append(H.make_tensor_value_info(name+'_scores',T.FLOAT,[None,k]))
        weights.extend([numpy_helper.from_array(a,name+'_w'),numpy_helper.from_array(b,name+'_b')])
        nodes.extend([H.make_node('Gemm',[name,name+'_w',name+'_b'],[name+'_logits']),H.make_node('Softmax',[name+'_logits'],[name+'_scores'],axis=1)])
    net=H.make_model(H.make_graph(nodes,'wrist_rgb_shape_and_door',inputs,outputs,weights),opset_imports=[H.make_opsetid('',17)])
    net.ir_version=9
    onnx.checker.check_model(net)
    onnx.save(net,str(ROOT/'wrist32.onnx'))
    (OUT/'classifier.json').write_text(json.dumps(summary,indent=2))

