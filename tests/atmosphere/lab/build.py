# ruff: noqa
import sys,json,time,pickle,cv2,numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS=None
import os; S = os.environ['LAB'] + '/'
from agentmap.core import Camera
from agentmap.atmosphere import geometry as G, place as P, relight as R
from agentmap.atmosphere.rays import *
from agentmap.atmosphere.detail import *
k='ee0f0c46';HEAD=62;CH=2.5
L=json.load(open(S+'an/labels.json'))
lut=np.zeros(256,'u1')
for i,n in L.items():
  for w in n.split(', '):
    if w in P.ADE:lut[int(i)]=P.ADE[w];break
def load(n,size=None):
  z=np.load(S+f'an/{k}_{n}_depth.npz');d=z['depth'];import os
  if os.path.exists(S+f'an/{k}_{n}_seg.npz'):kd=lut[np.load(S+f'an/{k}_{n}_seg.npz')['label']]
  else:
    c=Camera(heading=float(z['h']),pitch=float(z['p']),hfov=float(z['f']));r=rays(c,d.shape[1],d.shape[0]);nn=G.normals(r*(d/G._slant(c,r))[...,None],r)
    kd=np.where(z['sky']>.5,P.Kind.SKY,np.where((nn[...,2]>.9)&(r[...,2]<-.1),P.Kind.ROAD,P.Kind.BUILDING)).astype('u1')
  kk=cv2.resize(kd,d.shape[::-1],interpolation=cv2.INTER_NEAREST)
  cam=Camera(heading=float(z['h']),pitch=float(z['p']),hfov=float(z['f']))
  # both must say sky, unless the network for depth is certain
  sky=(z['sky']>.3)&((kk==P.Kind.SKY)|(z['sky']>.8))
  return cam,d,sky,kd,kk
t=time.time()
tiles=[];K=[]
for n in ['hero']+[f'r{i}' for i in range(8)]:
  cam,d,sky,kd,kk=load(n);tiles.append(G.DepthTile(cam,d,sky,np.isin(kk,(P.Kind.ROAD,P.Kind.PAVING))));K.append((cam,kd,sky))
pc=Camera(heading=HEAD,projection='equirectangular')
dist,own=G.fuse(tiles,pc,4096,2048,CH,first=0);print('fuse',time.time()-t)
# kinds: best centred tile wins
kind=np.zeros(dist.shape,'u1');best=np.zeros(dist.shape,'f4');dr=rays(pc,4096,2048)
for cam,kd,sky in K:
  h,w=kd.shape;x,y=project(cam,w,h,dr);ok=(x>0)&(x<w-1)&(y>0)&(y<h-1);x=np.where(ok,x,0);y=np.where(ok,y,0)
  b=np.where(ok,np.minimum(np.minimum(x,w-1-x)/w,np.minimum(y,h-1-y)/h),0);v=sample(kd,x,y,how=cv2.INTER_NEAREST)
  kind=np.where(b>best,v,kind);best=np.maximum(best,b)
kind[dist>=G.FAR]=P.Kind.SKY;kind[(kind==P.Kind.SKY)&(dist<G.FAR)]=P.Kind.OTHER
pano=to_linear(np.asarray(Image.open(S+f'hd/{k}.jpg').convert('RGB')))
t=time.time();pl=P.understand(shrink(pano,3072,1536),pc,dist,kind,CH);print('understand',time.time()-t,'exposure',pl.exposure)
for kn in P.Kind:
  m=cv2.resize(pl.kind,pl.albedo.shape[1::-1],interpolation=0)==kn
  if m.any():print(kn.name,m.mean().round(3),np.median(pl.albedo[m],0).round(3),np.median(pl.before[m],0).round(3))
hero=Camera(heading=57,pitch=8,hfov=90);W,H=3840,2160
im=reproject(pano,pc,hero,W,H);del pano
dh=own[0];kh=lut[np.load(S+f'an/{k}_hero_seg.npz')['label']]
kf=cv2.resize(kh,(1288,728),interpolation=0);skl=dh>=G.FAR
kh=np.where(cv2.resize(skl.astype('u1'),kh.shape[::-1],interpolation=0)>0,P.Kind.SKY,np.where(kh==P.Kind.SKY,P.Kind.OTHER,kh)).astype('u1')
t=time.time();pic=R.take_apart(im,hero,pl,dh,kh);print('apart',time.time()-t)
pickle.dump(pic,open(S+'w/pic.pkl','wb'),protocol=4)
def sv(n,a):Image.fromarray((np.clip(a,0,1)*255).astype('u1')).resize((1920,1080)).save(S+f'w/{n}')
o=np.vstack([np.hstack([to_srgb(np.clip(np.pi*pic.own/pl.exposure/np.maximum(pic.before,.015),0,1)),to_srgb(pic.before)]),np.hstack([pic.normals*.5+.5,np.repeat(pic.sky[...,None],3,-1)])]);sv('b_layers.jpg',o)
Image.fromarray((to_srgb(np.concatenate([pl.photo,pl.albedo,pl.before],0))*255).astype('u1')).save(S+'w/b_place.jpg')
