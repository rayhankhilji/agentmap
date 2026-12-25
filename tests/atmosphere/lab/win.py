# ruff: noqa
# boxes by Grounding DINO on overlapping crops, masks by SAM2. usage: win.py id heading out H,P,F,W,Hh cols rows
from nets import *
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection, Sam2Processor, Sam2Model
k,head,out=sys.argv[1],float(sys.argv[2]),sys.argv[3];h,p,fv,W,H=map(float,sys.argv[4].split(','));W,H=int(W),int(H);nc,nr=int(sys.argv[5]),int(sys.argv[6])
sp=lambda r:glob.glob(S+f'hf/hub/models--{r}/snapshots/*')[0]
pano=np.asarray(Image.open(S+f'hd/{k}.jpg').convert('RGB'))
im=reproject(pano,Camera(heading=head,projection='equirectangular'),Camera(heading=h,pitch=p,hfov=fv),W,H)
gp=AutoProcessor.from_pretrained(sp('IDEA-Research--grounding-dino-base'));g=AutoModelForZeroShotObjectDetection.from_pretrained(sp('IDEA-Research--grounding-dino-base')).eval()
crops=[(0,0,W,H)]
cw,ch=int(W/nc*1.3),int(H/nr*1.3)
for r in range(nr):
  for c in range(nc):
    x0=int((W-cw)*c/max(nc-1,1));y0=int((H-ch)*r/max(nr-1,1));crops.append((x0,y0,x0+cw,y0+ch))
B=[];Sc=[];Lb=[]
for x0,y0,x1,y1 in crops:
  a=Image.fromarray(im[y0:y1,x0:x1]);t=time.time()
  x=gp(images=a,text='a window. a glass door. a shop window. a street lamp. a wall lamp.',return_tensors='pt')
  with torch.inference_mode():o=g(**x)
  r=gp.post_process_grounded_object_detection(o,x.input_ids,threshold=.22,text_threshold=.2,target_sizes=[a.size[::-1]])[0]
  bb=r['boxes'].numpy()
  lab=r.get('text_labels',r['labels'])
  for b,s,l in zip(bb,r['scores'].tolist(),lab):
    bw,bh=b[2]-b[0],b[3]-b[1]
    if bw*bh>.35*a.size[0]*a.size[1]:continue
    e=6
    if (b[0]<e and x0>0)or(b[1]<e and y0>0)or(b[2]>a.size[0]-e and x1<W)or(b[3]>a.size[1]-e and y1<H):continue
    B.append(b+[x0,y0,x0,y0]);Sc.append(s);Lb.append(l)
  print(len(bb),time.time()-t,flush=True)
B=np.array(B);Sc=np.array(Sc)
from torchvision.ops import nms
kp=nms(torch.tensor(B).float(),torch.tensor(Sc).float(),.5).numpy();B=B[kp];Sc=Sc[kp];Lb=[Lb[i] for i in kp]
print(len(B),flush=True)
sm=Sam2Model.from_pretrained(sp('facebook--sam2.1-hiera-base-plus')).eval();pp=Sam2Processor.from_pretrained(sp('facebook--sam2.1-hiera-base-plus'))
inst=np.zeros((H,W),'i2');meta=[]
order=np.argsort(-(B[:,2]-B[:,0])*(B[:,3]-B[:,1]))
for r in crops[1:]:
  x0,y0,x1,y1=r;cx,cy=(B[:,0]+B[:,2])/2,(B[:,1]+B[:,3])/2
  # each box is handled in the crop whose centre is closest
  d=np.array([[((a+c)/2-u)**2+((b+e)/2-v)**2 for a,b,c,e in crops[1:]] for u,v in zip(cx,cy)]);own=np.array([i for i in order if d[i].argmin()==crops[1:].index(r)],int)
  if not len(own):continue
  a=Image.fromarray(im[y0:y1,x0:x1]);bx=(B[own]-[x0,y0,x0,y0]).clip(0,[x1-x0-1,y1-y0-1]*2)
  i=pp(images=a,input_boxes=[bx.tolist()],return_tensors='pt')
  with torch.inference_mode():o=sm(**i,multimask_output=False)
  m=pp.post_process_masks(o.pred_masks,i['original_sizes'])[0].numpy()[:,0]
  for q,j in zip(m,own):
    meta.append(dict(id=len(meta)+1,label=Lb[j],score=float(Sc[j]),box=B[j].tolist()));s=inst[y0:y1,x0:x1];s[q]=len(meta)
np.savez_compressed(S+f'an/{k}_{out}_win.npz',inst=inst,cam=[h,p,fv]);json.dump(meta,open(S+f'an/{k}_{out}_win.json','w'))
rng=np.random.default_rng(1);pal=rng.integers(60,255,(len(meta)+1,3));o=im.copy();o[inst>0]=(im[inst>0]*.45+pal[inst[inst>0]]*.55).astype('u1')
for q in meta:cv2.rectangle(o,tuple(int(v) for v in q['box'][:2]),tuple(int(v) for v in q['box'][2:]),(0,255,0) if 'lamp' not in q['label'] else (255,0,0),3)
Image.fromarray(o).resize((1920,1080) if W>H else (1000,1222)).save(S+f'w/win_{out}.jpg',quality=90)
