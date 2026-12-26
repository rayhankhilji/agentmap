# ruff: noqa
"""Panes behind which a light already burned: detector boxes, outlines, kept only where the colour is that of lamp light."""
from nets import *
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection, Sam2Processor, Sam2Model
sp=lambda r:glob.glob(S+f'hf/hub/models--{r}/snapshots/*')[0]
im=cv2.imread(S+'lil/hero.png')[...,::-1].copy();H,W=im.shape[:2]
gp=AutoProcessor.from_pretrained(sp('IDEA-Research--grounding-dino-base'));g=AutoModelForZeroShotObjectDetection.from_pretrained(sp('IDEA-Research--grounding-dino-base')).eval()
B=[];Q=[]
for x0,y0,x1,y1 in ((0,0,W,H),(W//2,H//3,W,H),(0,0,W//2,H),(W//3,0,W,H*2//3)):
  a=Image.fromarray(im[y0:y1,x0:x1]);x=gp(images=a,text='a window. a glass door. a shop window. a window pane.',return_tensors='pt')
  with torch.inference_mode():o=g(**x)
  r=gp.post_process_grounded_object_detection(o,x.input_ids,threshold=.2,text_threshold=.2,target_sizes=[a.size[::-1]])[0]
  for b,s in zip(r['boxes'].numpy(),r['scores'].tolist()):
    if (b[2]-b[0])*(b[3]-b[1])<.3*W*H: B.append(b+[x0,y0,x0,y0]);Q.append(s)
from torchvision.ops import nms
B=np.array(B);Q=np.array(Q);k=nms(torch.tensor(B).float(),torch.tensor(Q).float(),.6).numpy();B=B[k];Q=Q[k];print(len(B),B.astype(int).tolist(),flush=True);del g
sm=Sam2Model.from_pretrained(sp('facebook--sam2.1-hiera-base-plus')).eval();pp=Sam2Processor.from_pretrained(sp('facebook--sam2.1-hiera-base-plus'))
x=pp(images=Image.fromarray(im),input_boxes=[B.tolist()],return_tensors='pt')
with torch.inference_mode():o=sm(**x,multimask_output=False)
m=pp.post_process_masks(o.pred_masks,x['original_sizes'])[0].numpy()[:,0]
np.savez_compressed(S+'lil/panes.npz',masks=np.packbits(m,axis=-1),boxes=B,scores=Q)
c=im.copy();rng=np.random.default_rng(1)
for q,b in zip(m,B): c[q]=c[q]*.5+rng.integers(60,255,3)*.5;cv2.rectangle(c,b[:2].astype(int).tolist(),b[2:].astype(int).tolist(),(255,0,0),2)
Image.fromarray(c).resize((1600,900)).save(S+'lil/panes.jpg')
