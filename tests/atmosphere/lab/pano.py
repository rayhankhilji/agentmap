# ruff: noqa
# usage: pano.py id heading  -> per tile depth + ade labels, cached
from nets import *
k,head=sys.argv[1],float(sys.argv[2]);what=sys.argv[3]
pano=np.asarray(Image.open(S+f'hd/{k}.jpg').convert('RGB'));src=Camera(heading=head,projection='equirectangular')
import os;os.makedirs(S+'an',exist_ok=True)
tiles={f'r{i}':Camera(heading=(head-5+45*i)%360,pitch=15,hfov=90) for i in range(8)}
if what=='depth':
  m=da3('da3mono-large','DA3MONO-LARGE')
else:
  from transformers import AutoImageProcessor, EomtForUniversalSegmentation
  p=glob.glob(S+'hf/hub/models--tue-mps--ade20k_panoptic_eomt_large_1280/snapshots/*')[0]
  pr=AutoImageProcessor.from_pretrained(p);m=EomtForUniversalSegmentation.from_pretrained(p).eval()
if len(sys.argv)>4: tiles={'hero':Camera(heading=57,pitch=8,hfov=90) if k=='ee0f0c46' else Camera(heading=146,pitch=10,hfov=98)}
for n,c in tiles.items():
  f=S+f'an/{k}_{n}_{what}.npz'
  if os.path.exists(f):continue
  W,H=(1008,1232) if n!='hero' else (1288,728)
  t=time.time()
  if what=='depth':
    im=reproject(cv2.GaussianBlur(pano,(0,0),1.0),src,c,W,H)
    with torch.inference_mode():o=m(prep(im)[None,None])
    np.savez(f,depth=o['depth'][0,0].float().numpy(),sky=o['sky'][0,0].float().numpy(),h=c.heading,p=c.pitch,f=c.hfov)
  else:
    W,H=(1280,1564) if n!='hero' else (2576,1456)
    im=reproject(cv2.GaussianBlur(pano,(0,0),.6),src,c,W,H)
    x=pr(images=Image.fromarray(im),return_tensors='pt')
    with torch.inference_mode():o=m(**{a:b for a,b in x.items() if a!='patch_offsets'})
    r=pr.post_process_panoptic_segmentation(o,threshold=.5,target_sizes=[(H,W)]) [0]
    seg=r['segmentation'].numpy();lab=np.full(seg.shape,255,'u1')
    for q in r['segments_info']:lab[seg==q['id']]=q['label_id']
    np.savez_compressed(f,label=lab,inst=seg.astype('i2'),h=c.heading,p=c.pitch,f=c.hfov);json.dump(m.config.id2label,open(S+'an/labels.json','w'))
    print({m.config.id2label[q['label_id']] for q in r['segments_info']})
  print(n,time.time()-t,flush=True)
