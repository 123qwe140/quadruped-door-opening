from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import DEFAULT_CFG
import numpy as np,torch,time
from torch import nn
torch.manual_seed(4097)
model=DetectionModel('yolov8n.yaml',nc=3,verbose=False).cuda().to(memory_format=torch.channels_last)
model.load_state_dict(torch.load('bay_yolov8n.pt',map_location='cpu',weights_only=True))
model.cpu().to(memory_format=torch.contiguous_format).eval().fuse(verbose=False)
model.model[-1].export=True
model.model[-1].format='onnx'
torch.onnx.export(model,torch.zeros((1,3,128,128)),'bay.onnx',opset_version=17,dynamo=False,input_names=['rgb'],output_names=['detect'],dynamic_axes={'rgb':{0:'batch'},'detect':{0:'batch'}})
print('exported')
