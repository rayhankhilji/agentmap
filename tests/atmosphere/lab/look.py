# ruff: noqa
"""What the networks see in one view of a panorama: distance, materials, panes and lamps. Each runs in its own process
and in half precision, so that memory goes back before the next one starts.
usage: look.py cut <folder> <pano.jpg> <heading> <view heading> <pitch> <hfov>;  look.py depth|kinds|find <folder>"""
import sys,os,json,time,types,glob,struct,resource
os.environ.setdefault('HF_HUB_OFFLINE','1')
import numpy as np,cv2
import os; S = os.environ['LAB'] + '/'
pass
from agentmap.core import Camera
from agentmap.atmosphere.rays import reproject
peak=lambda:resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024
HUB=S+'hf/hub/models--'
def cut(d,pano,head,h,p,f):
  im=cv2.imread(pano)[...,::-1];src=Camera(heading=float(head),projection='equirectangular');os.makedirs(d,exist_ok=True)
  hero=Camera(heading=float(h),pitch=float(p),hfov=float(f));cv2.imwrite(d+'/view.png',reproject(im,src,hero,2560,1440)[...,::-1])
  im=cv2.resize(im,(6144,3072),interpolation=cv2.INTER_AREA);cv2.imwrite(d+'/pano.png',cv2.resize(im,(3072,1536),interpolation=cv2.INTER_AREA)[...,::-1]);T={'hero':(hero,1288,728)}
  for i in range(8):T[f'r{i}']=(Camera(heading=(float(head)-5+45*i)%360,pitch=15,hfov=90),504,616)
  for n,(c,W,H) in T.items():
    cv2.imwrite(f'{d}/{n}.png',reproject(cv2.GaussianBlur(im,(0,0),.8 if n=='hero' else 2.),src,c,W,H)[...,::-1])
  del im
  for k,v in enumerate(json.load(open(d+'/view.json')).get('neighbours',[]) if os.path.exists(d+'/view.json') else []):
    im=cv2.imread(d+f'/near{k}.jpg')[...,::-1];im=cv2.GaussianBlur(cv2.resize(im,(6144,3072),interpolation=cv2.INTER_AREA),(0,0),.8);src=Camera(heading=v['heading'],projection='equirectangular')
    for i in range(10):cv2.imwrite(f'{d}/n{10*k+i}.png',reproject(im,src,Camera(heading=(v['heading']+36*i)%360,pitch=20,hfov=50),560,700)[...,::-1])
  json.dump({n:[c.heading,c.pitch,c.hfov] for n,(c,_,_) in T.items()}|{'pano':[float(head)]},open(d+'/tiles.json','w'))
def fill(m,path,rename=lambda k:k,dtype=None):
  """Weights from the file straight into the model, one at a time: never two copies in memory."""
  import torch
  own=dict(m.named_parameters())|dict(m.named_buffers());done=0
  with open(path,'rb') as f,torch.no_grad():
    n=struct.unpack('<Q',f.read(8))[0];head=json.loads(f.read(n))
    for k,v in sorted(((k,v) for k,v in head.items() if k!='__metadata__'),key=lambda q:q[1]['data_offsets'][0]):
      t=own.get(rename(k))
      if t is None:continue
      f.seek(8+n+v['data_offsets'][0]);raw=np.fromfile(f,{'F32':'<f4','I64':'<i8','BOOL':'?'}[v['dtype']],int(np.prod(v['shape'])) if v['shape'] else 1)
      t.copy_(torch.from_numpy(raw).reshape(v['shape']));done+=1
  print('weights',done,'of',len(own),flush=True);return m
def half():
  import torch
  torch.set_num_threads(4);torch.set_default_dtype(torch.bfloat16);torch.nn.init.trunc_normal_=lambda t,*a,**k:t;return torch
def strips(m,names,n=6):
  """The widest layers work token by token: a sixth at a time gives the same result with less in memory."""
  import torch
  for k,q in m.named_modules():
    if type(q).__name__ in names:
      q.forward=(lambda f:lambda x,*a,**w:torch.cat([f(c) for c in x.chunk(n,1)],1))(q.forward)
def snap(r):return glob.glob(HUB+r+'/snapshots/*')[0]
def depth(d):
  torch=half()
  if not hasattr(torch.jit,'script'):torch.jit.script=lambda f=None,**k:f
  quant=torch.quantile;torch.quantile=lambda a,*k,**w:quant(a.float(),*k,**w).to(a.dtype)
  from depth_anything_3.cfg import create_object,load_config
  import depth_anything_3 as D3
  m=create_object(load_config(os.path.join(list(D3.__path__)[0],'configs','da3mono-large.yaml'))).eval()
  fill(m,snap('depth-anything--DA3MONO-LARGE')+'/model.safetensors',lambda k:k.removeprefix('model.'));print('loaded',peak(),flush=True)
  strips(m,('Mlp',))
  import depth_anything_3.model.dpt as dpt
  def fuse(self,*xs,size=None):   # 1x1 convolution before the enlargement instead of after: same numbers, a third of the memory
    y=xs[0]
    if self.has_residual and len(xs)>1:y=y+self.resConfUnit1(xs[1])
    y=self.out_conv(self.resConfUnit2(y));size=size or self.size or (y.shape[-2]*2,y.shape[-1]*2)
    return torch.nn.functional.interpolate(y,size=size,mode='bilinear',align_corners=self.align_corners)
  dpt.FeatureFusionBlock.forward=fuse
  class Later:   # the last enlargement, worked out strip by strip when the final layers ask for it
    def __init__(self,x,size):self.x,self.size=x,size
    def rows(self,u,v):
      H,W=self.size;h=self.x.shape[-2];y=torch.arange(u,v,dtype=torch.float32)*(h-1)/(H-1);i=y.floor().long().clamp(0,h-2);t=(y-i).to(self.x.dtype)[:,None]
      return torch.nn.functional.interpolate(self.x[:,:,i].float()*(1-t.float())+self.x[:,:,i+1].float()*t.float(),size=(v-u,W),mode='bilinear',align_corners=True)
  assert not m.head.pos_embed;dpt.custom_interpolate=lambda x,size=None,**k:Later(x,size)
  def last(f):
    def g(z):
      H=z.size[0];out=[]
      for a in range(0,H,104):
        b=min(a+104,H);u,v=max(a-1,0),min(b+1,H);out.append(f(z.rows(u,v))[:,:,a-u:a-u+b-a])
      return torch.cat(out,2)
    return g
  for q in (m.head.scratch.output_conv2,m.head.scratch.sky_output_conv2):q.float()   # rounding to half precision would show as steps on walls
  for q in (m.head.scratch.output_conv2,m.head.scratch.sky_output_conv2):q.forward=last(q.forward)
  M,D=torch.tensor([.485,.456,.406]),torch.tensor([.229,.224,.225]);t=time.time()
  for n in ['hero']+[f'r{i}' for i in range(8)]:
    a=cv2.imread(f'{d}/{n}.png')[...,::-1].astype('f4')/255
    with torch.inference_mode():o=m(((torch.from_numpy(a).to(torch.bfloat16)-M)/D).permute(2,0,1)[None,None])
    print(n,peak(),flush=True)
    np.savez(f'{d}/{n}_depth.npz',depth=o['depth'][0,0].float().numpy(),sky=o['sky'][0,0].float().numpy())
  print('depth %.1f s'%(time.time()-t))
def kinds(d):
  torch=half();from PIL import Image;from transformers import AutoConfig,AutoImageProcessor,EomtForUniversalSegmentation
  p=snap('tue-mps--ade20k_panoptic_eomt_large_1280');pr=AutoImageProcessor.from_pretrained(p);m=EomtForUniversalSegmentation(AutoConfig.from_pretrained(p)).eval()
  fill(m,p+'/model.safetensors');print('loaded',peak(),flush=True);strips(m,('EomtMLP',))
  def predict(self,x):
    q=x[:,:self.config.num_queries];p=x[:,self.config.num_queries+self.embeddings.num_prefix_tokens:].transpose(1,2).reshape(1,-1,*self.grid_size)
    cl=self.class_predictor(q);q=self.mask_head(q);p=self.upscale_block.block[0](p);out=[];h=p.shape[-2]
    for a in range(0,h,20):   # in strips with one row to spare on both sides
      u,v=max(a-1,0),min(a+21,h);z=self.upscale_block.block[1](p[:,:,u:v]);z=z[:,:,(a-u)*2:(a-u)*2+2*(min(a+20,h)-a)];out.append(torch.einsum('bqc,bchw->bqhw',q,z))
    return torch.cat(out,2),cl
  if len(m.upscale_block.block)==2:type(m).predict=predict
  im=Image.open(d+'/view.png');im=im.resize((1280,720),3);t=time.time()
  x=pr(images=im,return_tensors='pt');print({k:tuple(v.shape) if hasattr(v,'shape') else v for k,v in x.items()})
  with torch.inference_mode():o=m(pixel_values=x['pixel_values'].to(torch.bfloat16))
  print('network',peak(),flush=True);torch.set_default_dtype(torch.float32)
  # Only the few objects it is sure of are blown up to full size, one at a time.
  pc=o['class_queries_logits'][0].float().softmax(-1)[:,:-1];sc,la=pc.max(-1);good=[int(q) for q in torch.nonzero(sc>.5)[:,0]]
  mk=o['masks_queries_logits'][0];best=np.zeros((720,1280),'f4');who=np.full(best.shape,-1,'i2');area={}
  for q in good:
    a=mk[q].float().sigmoid().numpy();a=cv2.resize(a,(1280,1280),interpolation=cv2.INTER_LINEAR)[:720];area[q]=(a>=.5).sum();a=a*float(sc[q]);w=a>best;best[w]=a[w];who[w]=q
  lab=np.full(best.shape,255,'u1');names=set()
  for q in good:
    w=who==q
    if w.sum()<.8*max(area[q],1) and w.sum()<200:continue
    if area[q]:lab[w]=int(la[q]);names.add(m.config.id2label[int(la[q])])
  np.savez_compressed(d+'/hero_seg.npz',label=lab);print(sorted(names),'kinds %.1f s'%(time.time()-t))
ASK={'window':'a window. a glass door. a shop window. a window pane.','lamp':'a street lamp. a lantern. a street light.'}
def find(d):
  """Boxes round panes and street lamps: whole view, then parts of it at twice the size."""
  torch=half();torch.set_default_dtype(torch.float32);from PIL import Image;from torchvision.ops import nms;from transformers import AutoConfig,AutoProcessor,AutoModelForZeroShotObjectDetection as A
  p=snap('IDEA-Research--grounding-dino-'+os.environ.get('DINO','tiny'));pr=AutoProcessor.from_pretrained(p);DT=torch.bfloat16 if HALF else torch.float32;m=A.from_pretrained(p,dtype=DT).eval()
  if HALF:   # placing the boxes needs full precision; reading picture and words does not
    big=(m.model.backbone,m.model.text_backbone)
    for n,q in m.named_children():
      if n!='model':q.float()
    for n,q in m.model.named_children():
      if n not in ('backbone','text_backbone'):q.float()
    for n,q in m.model.named_parameters(recurse=False):q.data=q.data.float()
    def up(o):return o.float() if torch.is_tensor(o) and o.is_floating_point() else type(o)(up(q) for q in o) if type(o) in (list,tuple) else o
    def out(mod,i,o):
      if isinstance(o,(list,tuple)):return up(o)
      for k in list(o.keys()):o[k]=up(o[k])
      return o
    for q in big:q.register_forward_hook(out)
  strips(m,('GroundingDinoSwinMLP','SwinMLP'))
  print('loaded',peak(),flush=True);t=time.time()
  im=cv2.imread(d+'/view.png')[...,::-1];H,W=im.shape[:2];found={}
  a,b=W*14//25,H*14//25;all4=((0,0,W,H),(0,0,a,b),(W-a,0,W,b),(0,H-b,a,H),(W-a,H-b,W,H));P={'window':all4,'lamp':all4[:3]+((W//4,H//5,W//4+a,H//5+b),)}
  for k,text in ASK.items():
    B,Q=[],[]
    for x0,y0,x1,y1 in P[k]:
      a=Image.fromarray(im[y0:y1,x0:x1].copy());a.thumbnail((832,468));z=(x1-x0)/a.size[0];x=pr(images=a,text=text,return_tensors='pt',size={'shortest_edge':468,'longest_edge':832})
      x['pixel_values']=x['pixel_values'].to(DT)
      with torch.inference_mode():o=m(**x)
      o['logits']=o['logits'].float();o['pred_boxes']=o['pred_boxes'].float()
      r=pr.post_process_grounded_object_detection(o,x.input_ids,threshold=.22,text_threshold=.2,target_sizes=[a.size[::-1]])[0]
      for b,s in zip(r['boxes'].numpy(),r['scores'].tolist()):
        if (b[2]-b[0])*(b[3]-b[1])*z*z<.3*W*H:B.append(b*z+[x0,y0,x0,y0]);Q.append(s)
    B=np.array(B).reshape(-1,4);Q=np.array(Q);i=nms(torch.tensor(B).float(),torch.tensor(Q).float(),.6).numpy() if len(B) else [];found[k]=[[*map(float,B[j]),float(Q[j])] for j in i];print(k,len(i),peak(),[round(float(Q[j]),2) for j in i][:8],flush=True)
  # Lamps behind the camera light the scene too.
  found['round']=[]
  found['near']=[]
  for kind,n in (('round',8),('near',20)):
    for i in range(n):
      q=f'{d}/{kind[0]}{i}.png'
      if not os.path.exists(q):continue
      a=Image.open(q).convert('RGB');x=pr(images=a,text=ASK['lamp'],return_tensors='pt',size={'shortest_edge':a.size[0],'longest_edge':832});x['pixel_values']=x['pixel_values'].to(DT)
      with torch.inference_mode():o=m(**x)
      o['logits']=o['logits'].float();o['pred_boxes']=o['pred_boxes'].float()
      r=pr.post_process_grounded_object_detection(o,x.input_ids,threshold=.28 if kind=='round' else .16,text_threshold=.16,target_sizes=[a.size[::-1]])[0]
      # In the second panorama even faint finds count: direction and size must fit there anyway.
      ar=lambda b:(b[2]-b[0])*(b[3]-b[1])/(a.size[0]*a.size[1]);k=nms(r['boxes'],r['scores'],.6).tolist() if len(r['boxes']) else []
      found[kind]+=[[i,*map(float,r['boxes'][j]),float(r['scores'][j])] for j in k if ar(r['boxes'][j])<.15][:14]
  print('round',len(found['round']),'near',len(found['near']),peak())
  json.dump(found,open(d+'/found.json','w'));print('find %.1f s'%(time.time()-t))
def inbox(q,sc,b,size):
  """Of three outlines the likeliest that stays inside the box: a lamp on a wall must not become the wall."""
  W,H=size;h,w=q.shape[1:];x0,y0,x1,y1=(int(b[0]*w/W),int(b[1]*h/H),int(np.ceil(b[2]*w/W)),int(np.ceil(b[3]*h/H)));ok=[]
  for i in range(len(q)):
    m=q[i]>0;n=m.sum();a=m[max(y0-1,0):y1+1,max(x0-1,0):x1+1].sum()
    if n>0 and a>.8*n and a>.05*(x1-x0)*(y1-y0):ok.append((float(sc[i]),i))
  return q[max(ok)[1]] if ok else q[int(np.argmax(sc))]
def outline(d):
  """The outline inside each box."""
  torch=half();torch.set_default_dtype(torch.float32);from PIL import Image;from transformers import Sam2Config,Sam2Processor,Sam2Model
  p=snap('facebook--sam2.1-hiera-base-plus');pr=Sam2Processor.from_pretrained(p);m=Sam2Model(Sam2Config.from_pretrained(p)).eval();fill(m,p+'/model.safetensors');t=t0=time.time()
  im=Image.open(d+'/view.png').convert('RGB');f=json.load(open(d+'/found.json'));B=[b[:4] for k in ASK for b in f[k]];w=[k for k in ASK for b in f[k]];M=[]
  x=pr(images=im,input_boxes=[B],return_tensors='pt')
  with torch.inference_mode():
    e=m.get_image_embeddings(x['pixel_values'])
    for a in range(0,len(B),6):
      o=m(image_embeddings=e,input_boxes=x['input_boxes'][:,a:a+6],multimask_output=False)
      three=m(image_embeddings=e,input_boxes=x['input_boxes'][:,a:a+6],multimask_output=True) if 'lamp' in w[a:a+6] else None
      for k,q in enumerate(o.pred_masks[0,:,0].numpy()):
        if w[a+k]=='lamp':q=inbox(np.concatenate([q[None],three.pred_masks[0,k].numpy()]),np.r_[float(o.iou_scores[0,k,0])+.02,three.iou_scores[0,k].numpy()],B[a+k],im.size)
        M.append(np.packbits(cv2.resize(q,im.size,interpolation=cv2.INTER_LINEAR)>0,axis=-1))
  np.savez_compressed(d+'/outlines.npz',masks=np.array(M),kind=np.array(w),box=np.array(B));print(len(M),'outline %.1f s'%(time.time()-t))
  del e
  # Lamps in the views behind the camera and in the second panorama.
  extra={}
  for kind in ('round','near'):
    R=f.get(kind,[]);out=[None]*len(R)
    for t in sorted({q[0] for q in R}):
      J=[i for i,q in enumerate(R) if q[0]==t];a=Image.open(f'{d}/{kind[0]}{t}.png').convert('RGB');x=pr(images=a,input_boxes=[[R[i][1:5] for i in J]],return_tensors='pt')
      with torch.inference_mode():
        e=m.get_image_embeddings(x['pixel_values'])
        for c in range(0,len(J),4):
          B4=x['input_boxes'][:,c:c+4];o=m(image_embeddings=e,input_boxes=B4,multimask_output=False);three=m(image_embeddings=e,input_boxes=B4,multimask_output=True)
          for k,i in enumerate(J[c:c+4]):
            q=inbox(np.concatenate([o.pred_masks[0,k].numpy(),three.pred_masks[0,k].numpy()]),np.r_[float(o.iou_scores[0,k,0])+.02,three.iou_scores[0,k].numpy()],R[i][1:5],a.size);out[i]=np.packbits(cv2.resize(q,a.size,interpolation=cv2.INTER_LINEAR)>0,axis=-1)
          del o,three
        del e
    extra[kind]=np.array(out)
  np.savez_compressed(d+'/outlines2.npz',**extra);print('others outlined %.1f s'%(time.time()-t0),{k:len(v) for k,v in extra.items()})
  im=np.array(im);c=im.copy();rng=np.random.default_rng(1)
  for q,k,b in zip(M,w,B):
    q=np.unpackbits(q,axis=-1)[:,:im.shape[1]]>0;c[q]=c[q]*.5+(rng.integers(60,255,3) if k=='window' else np.array([255,0,0]))*.5;cv2.rectangle(c,(int(b[0]),int(b[1])),(int(b[2]),int(b[3])),(255,0,0) if k=='lamp' else (0,160,255),3)
  Image.fromarray(c).resize((1600,900)).save(d+'/outlines.jpg',quality=85)
HALF=os.environ.get('HALF','1')=='1'
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:]);print(sys.argv[1],'peak MB',peak())
