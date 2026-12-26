# ruff: noqa
"""The Lille view taken apart: shape, materials, own colour. Leaves w/lil.pkl."""
import os,json,time,pickle,cv2,numpy as np,resource
import os; S = os.environ['LAB'] + '/'
from agentmap.core import Camera
from agentmap.atmosphere import geometry as G, place as P, relight as R
from agentmap.atmosphere.rays import *
from agentmap.atmosphere.detail import *
k='c0dffa85';HEAD=123;CH=2.1;W,H=2560,1440
L=json.load(open(S+'an/labels.json'));lut=np.zeros(256,'u1')
for i,n in L.items():
  for w in n.split(', '):
    if w in P.ADE:lut[int(i)]=P.ADE[w];break
t0=time.time()
tiles=[];K=[]
for n in ['hero']+[f'r{i}' for i in range(8)]:
  z=np.load(S+f'an/{k}_{n}_depth.npz');d=z['depth'];f=S+f'an/{k}_{n}_seg.npz'
  if os.path.exists(f):kd=lut[np.load(f)['label']]
  else:
    c=Camera(heading=float(z['h']),pitch=float(z['p']),hfov=float(z['f']));r=rays(c,d.shape[1],d.shape[0]);nn=G.normals(r*(d/G._slant(c,r))[...,None],r)
    kd=np.where(z['sky']>.5,P.Kind.SKY,np.where((nn[...,2]>.9)&(r[...,2]<-.1),P.Kind.ROAD,P.Kind.BUILDING)).astype('u1');print(n,'materials from shape only')
  kk=cv2.resize(kd,d.shape[::-1],interpolation=0);cam=Camera(heading=float(z['h']),pitch=float(z['p']),hfov=float(z['f']))
  sky=(z['sky']>.3)&((kk==P.Kind.SKY)|(z['sky']>.8))
  tiles.append(G.DepthTile(cam,d,sky,np.isin(kk,(P.Kind.ROAD,P.Kind.PAVING))));K.append((cam,kd))
pc=Camera(heading=HEAD,projection='equirectangular')
dist,own=G.fuse(tiles,pc,4096,2048,CH,first=0);dh=own[0];del own,tiles
# The lantern hangs where three panoramas place it; a network cannot tell how far a thing before the open sky is.
A=np.array(json.load(open(S+'lil/lamps.json'))['A']);far=np.linalg.norm(A)
for cam,dd in ((pc,dist),(K[0][0],dh)):
  r=rays(cam,dd.shape[1],dd.shape[0]);near=(r@(A/far).astype('f4')>np.cos(np.radians(5)))&(dd<G.FAR);dd[near]=far;print('lantern pixels',near.sum())
kind=np.zeros(dist.shape,'u1');best=np.zeros(dist.shape,'f4');dr=rays(pc,4096,2048)
for cam,kd in K:
  h,w=kd.shape;x,y=project(cam,w,h,dr);ok=(x>0)&(x<w-1)&(y>0)&(y<h-1);x=np.where(ok,x,0);y=np.where(ok,y,0)
  b=np.where(ok,np.minimum(np.minimum(x,w-1-x)/w,np.minimum(y,h-1-y)/h),0);v=sample(kd,x,y,how=cv2.INTER_NEAREST)
  kind=np.where(b>best,v,kind);best=np.maximum(best,b)
del dr,best
kind[dist>=G.FAR]=P.Kind.SKY;kind[(kind==P.Kind.SKY)&(dist<G.FAR)]=P.Kind.OTHER
raw=cv2.imread(S+f'hd/{k}.jpg')[...,::-1]
pl=P.understand(shrink(to_linear(shrink(raw,6144,3072)),3072,1536),pc,dist,kind,CH);print('exposure',pl.exposure,time.time()-t0)
for kn in P.Kind:
  m=cv2.resize(pl.kind,pl.albedo.shape[1::-1],interpolation=0)==kn
  if m.any():print(kn.name,m.mean().round(3),np.median(pl.albedo[m],0).round(3),np.median(pl.before[m],0).round(3))
hero=K[0][0];im=to_linear(reproject(raw,pc,hero,W,H));del raw
kh=K[0][1];skl=dh>=G.FAR
kh=np.where(cv2.resize(skl.astype('u1'),kh.shape[::-1],interpolation=0)>0,P.Kind.SKY,np.where(kh==P.Kind.SKY,P.Kind.OTHER,kh)).astype('u1')
pic=R.take_apart(im,hero,pl,dh,kh);print('apart',time.time()-t0,'peak MB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
pickle.dump(pic,open(S+'w/lil.pkl','wb'),protocol=4)
from PIL import Image
f=lambda a:(np.clip(cv2.resize(a.astype('f4'),(960,540),interpolation=3),0,1)*255).astype('u1')
g=lambda a:np.repeat(a[...,None],3,-1)
D=np.linalg.norm(pic.points,axis=-1)
pal=np.random.default_rng(3).random((16,3))
Image.fromarray(np.vstack([np.hstack([f(to_srgb(im)),f(to_srgb(np.clip(np.pi*pic.own/pl.exposure/np.maximum(pic.before,.015),0,1)))]),np.hstack([f(pic.normals*.5+.5),f(pal[pic.kind])]),np.hstack([f(g(np.clip(1.5/np.maximum(D,1.)**.6,0,1))),f(to_srgb(pic.before))])])).save(S+'lil/layers.jpg',quality=88)
