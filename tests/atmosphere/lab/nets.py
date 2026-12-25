# ruff: noqa
import sys,types,time,glob,json
import numpy as np, torch, cv2
import os; S = os.environ['LAB'] + '/'
sys.path.insert(0,'src')
from agentmap.core import Camera
from agentmap.atmosphere.rays import *
from PIL import Image
Image.MAX_IMAGE_PIXELS=None
torch.set_num_threads(4)
if not hasattr(torch.jit,"script"): torch.jit.script=lambda f=None,**k:f
from omegaconf import OmegaConf
def da3(name,repo):
  from depth_anything_3.cfg import create_object, load_config
  import depth_anything_3 as d,os
  c=load_config(os.path.join(os.path.dirname(d.__file__) if d.__file__ else list(d.__path__)[0],'configs',name+'.yaml'))
  m=create_object(c).eval()
  from safetensors.torch import load_file
  sd=load_file(glob.glob(S+f'hf/hub/models--depth-anything--{repo}/snapshots/*/model.safetensors')[0])
  sd={k.removeprefix('model.'):v for k,v in sd.items()}
  r=m.load_state_dict(sd,strict=False);print(name,'missing',len(r.missing_keys),'unexp',len(r.unexpected_keys))
  return m
M=torch.tensor([.485,.456,.406]);D=torch.tensor([.229,.224,.225])
def prep(a):return ((torch.from_numpy(a).float()/255-M)/D).permute(2,0,1)
