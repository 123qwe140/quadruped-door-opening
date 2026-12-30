from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import DEFAULT_CFG
import numpy as np,torch,time
from torch import nn
torch.manual_seed(4097)
torch.set_float32_matmul_precision('high')
files=[np.load('tiles/%02d.npz'%i) for i in range(26)]
def tensors(fs):
    return [torch.as_tensor(np.concatenate([f[k] for f in fs]),device='cuda') for k in fs[0].files]
img,cls,box,vec,z,w=tensors(files[:21])
v,c,b,X,Z,W=tensors(files[21:])
img=img.permute(0,3,1,2).float()/255
v=v.permute(0,3,1,2).float()/255
print(len(img),len(v),torch.bincount(c+1))
# Monocular object-centric metric depth via learned perspective correction.
select=(cls==0)
test=(c==0)
depth=nn.Sequential(nn.Linear(79,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1)).cuda()
opt=torch.optim.AdamW(depth.parameters(),lr=.005)
base=360/np.tan(np.deg2rad(46.5))*.18
for i in range(660):
    pred=depth(vec[select]).flatten()
    delta=pred-torch.log(z[select]*w[select]/base).float()
    loss=torch.nn.functional.smooth_l1_loss(delta,torch.zeros_like(delta),beta=.04)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if i in (149,399,659):
        e=(depth(X[test]).flatten().exp()*base/W[test]/Z[test]-1).abs()
        print(i,'depth-relative',e.mean().item(),e.median().item(),e.quantile(.95).item())
np.savez('metric3.npz',*[p.detach().cpu().numpy() for p in depth.parameters()])
model=DetectionModel('yolov8n.yaml',nc=3,verbose=False).cuda().to(memory_format=torch.channels_last)
model.load_state_dict(torch.load('bay_yolov8n.pt',map_location='cpu',weights_only=True))
model.args=DEFAULT_CFG
model.names={0:'lever',1:'knob',2:'bar'}
opt=torch.optim.AdamW(model.parameters(),lr=.0006)
scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,26,eta_min=.00012)
start=time.time()
for epoch in range(26):
    model.train()
    for j in torch.multinomial(1.0+1.5*(cls==2),len(img),replacement=True).split(96):
        valid=cls[j]>=0
        batch=dict(img=img[j].contiguous(memory_format=torch.channels_last),cls=cls[j][valid,None].float(),bboxes=box[j][valid].float(),batch_idx=valid.nonzero().flatten())
        opt.zero_grad()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            loss,parts=model(batch)
        loss.sum().backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),10.)
        opt.step()
    scheduler.step()
    model.eval()
    with torch.no_grad():
        y=torch.cat([model(g)[0] for g in v.split(96)])
        scores,ix=y[:,4:,:].flatten(1).max(1)
        pred=torch.where(scores>.45,ix//y.shape[-1],-1)
        print(epoch,round(time.time()-start,1),parts.tolist(),(pred==c).float().mean().item(),(pred[c==0]==0).sum().item())
torch.save(model.state_dict(),'bay3.pt')
model.cpu().to(memory_format=torch.contiguous_format).eval().fuse(verbose=False)
model.model[-1].export=True
model.model[-1].format='onnx'
torch.onnx.export(model,torch.zeros((1,3,128,128)),'bay3.onnx',opset_version=17,dynamo=False,input_names=['rgb'],output_names=['detect'],dynamic_axes={'rgb':{0:'batch'},'detect':{0:'batch'}})
print('exported')
