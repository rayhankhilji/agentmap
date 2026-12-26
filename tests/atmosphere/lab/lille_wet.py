# ruff: noqa
"""The night view on wet ground. usage: lille_wet.py <night> <name>"""
import sys,time,json,pickle,cv2,numpy as np,resource
import os; S = os.environ['LAB'] + '/'
from agentmap.atmosphere import relight as R,develop as D,trace as T,wet as WET
from agentmap.atmosphere.place import Kind,NORTH,GROUND,DEPTH_OF
from agentmap.atmosphere.rays import *
from agentmap.atmosphere.detail import *
REFL=6.   # mirrored shop: 1.4 stops below its true strength, between street and shop exposure
t0=time.time();src,out=sys.argv[1:3]
pic=pickle.load(open(S+'w/lil.pkl','rb'));pl=pic.place;W,H=pic.size;P=pic.points;cam=pic.camera
L=pickle.load(open(S+f'w/{src}.lay','rb'));rad=np.load(S+f'w/{src}.npy').astype('f4')
d3=dict(DEPTH_OF);d3[Kind.THIN]=.3;pl.thick=np.array([d3[Kind(i)] for i in range(len(Kind))],'f4')[pl.kind]
view=rays(cam,W,H)
def lantern_mask():
  hh,ww=pl.dist.shape;a0=view[130,962];r=int((.5-np.arcsin(a0[2])/np.pi)*hh);c=int((np.arctan2(a0[0],a0[1])/2/np.pi+.5)*ww);m=np.zeros((hh,ww),bool);m[r-70:r+70,c-90:c+90]=pl.dist[r-70:r+70,c-90:c+90]<100;return m
pl.thick[lantern_mask()]=0;pl.blocks=np.where(np.isin(pl.kind,GROUND),0,pl.thick).astype('f4')
tri=json.load(open(S+'lil/lamps.json'));tri['A']=(view[130,962]*np.linalg.norm(tri['A'])).tolist()
spots=[np.array(tri[n],'f4') for n in 'ABC'];warm=D.blackbody(2700).astype('f4')
# --- the ground seen from above, 2.5 cm a cell
a=np.radians(cam.heading);fw=np.array([np.sin(a),np.cos(a)]);rt=np.array([np.cos(a),-np.sin(a)]);CELL=.025
z=P[...,2];d=np.linalg.norm(P,axis=-1)
ground=np.isin(pic.kind,GROUND)&(z<-1.5)&(z>-3)&(pic.normals[...,2]>.8)
ground&=~(cv2.dilate((d<cv2.medianBlur(np.clip(d,0,60).astype('f4'),5)*.93).astype('u1'),np.ones((3,3)))>0)
u=P[...,:2]@rt;v=P[...,:2]@fw
U0,U1,V0,V1=-14,10,2.5,34;gw,gh=int((U1-U0)/CELL),int((V1-V0)/CELL)
near=ground&(v<V1)&(v>V0)&(u>U0)&(u<U1)
A=np.stack([u[near],v[near],np.ones(near.sum())],-1);plane=np.linalg.lstsq(A[::40],z[near][::40],rcond=None)[0]
i=((v[near]-V0)/.1).astype(int);j=((u[near]-U0)/.1).astype(int);cw,ch=int((U1-U0)/.1)+1,int((V1-V0)/.1)+1
hs=np.zeros((ch,cw),'f4');n=hs.copy();np.add.at(hs,(i,j),z[near]-A@plane);np.add.at(n,(i,j),1)
# coarse height, filled from its neighbours; low = below the street around it
bl=lambda s:cv2.GaussianBlur(hs,(0,0),s)/np.maximum(cv2.GaussianBlur(n,(0,0),s),1e-4)
fine_h,wide=bl(1.6),bl(13);low=cv2.resize(wide-fine_h,(gw,gh),interpolation=cv2.INTER_CUBIC)
gu,gv=np.meshgrid(U0+(np.arange(gw)+.5)*CELL,V0+(np.arange(gh)+.5)*CELL)
gz=gu*plane[0]+gv*plane[1]+plane[2]+cv2.resize(fine_h,(gw,gh),interpolation=cv2.INTER_CUBIC)
G3=np.concatenate([gu[...,None]*rt+gv[...,None]*fw,gz[...,None]],-1).astype('f4');x,y=project(cam,W,H,G3);del G3
ins=(x>0)&(x<W-1)&(y>0)&(y<H-1)
del n,hs
lum=np.log(np.maximum(sample((L['albedo'].astype('f4')@LUMA),np.where(ins,x,0),np.where(ins,y,0)),.01))*ins
# Joints are dark and lie low, worn tops are light and stand proud: relief of the setts, about a centimetre
g=lambda im,s:cv2.GaussianBlur(im,(0,0),s/CELL)
rel=np.clip(g(lum,.018)-g(lum,.10),-.5,.4)*.010/.3
nu=-cv2.Sobel(rel.astype('f4'),cv2.CV_32F,1,0,scale=1/(8*CELL));nv=-cv2.Sobel(rel.astype('f4'),cv2.CV_32F,0,1,scale=1/(8*CELL))
lim=np.minimum(1,.22/np.maximum(np.hypot(nu,nv),1e-6));nu*=lim;nv*=lim
print('slope of the setts, rms',np.sqrt((nu**2+nv**2)[ins&(gv<12)].mean()),'low places cm',np.percentile(low[ins&(gv<20)]*100,[5,50,90,98]))
level=.075                                   # water stands where the street lies 3 cm under its surroundings
pool=np.clip((low+rel*.8-level)/.008,0,1).astype('f4');pool=pool*pool*(3-2*pool);print('share of ground under water',pool[ins&(gv<20)].mean())
# --- back to the picture: slopes finer than a pixel become roughness
foot=np.where(near,np.maximum(d/ (W/(2*np.tan(np.radians(cam.hfov/2)))),0),0);foot=foot*np.sqrt(np.maximum(d/2.05,1))   # mean of width and length
gx=((u-U0)/CELL-.5).astype('f4');gy=((v-V0)/CELL-.5).astype('f4');inside=near
def back(im):return cv2.remap(im.astype('f4'),gx,gy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
sq=(nu**2+nv**2).astype('f4');sig=[0,.03,.08,.2];nx=ny=va=0.;lev=np.clip(np.interp(foot,[.012,.03,.08,.2],[0,1,2,3]),0,3)
for k,s in enumerate(sig):
  w=np.clip(1-np.abs(lev-k),0,1);f=(lambda q:q) if s==0 else (lambda q,s=s:g(q.astype('f4'),s))
  mu,mv,m2=f(nu),f(nv),f(sq);nx=nx+w*back(mu);ny=ny+w*back(mv);va=va+w*back(np.maximum(m2-mu**2-mv**2,0))
po=back(cv2.GaussianBlur(pool,(0,0),1.2))*inside
nx*=(1-po);ny*=(1-po);va*=(1-po)**2
N=np.concatenate([nx[...,None]*rt+ny[...,None]*fw,np.ones((H,W,1))],-1);N=(N/np.linalg.norm(N,axis=-1,keepdims=True)).astype('f4')
base=.10*(1-po)+.012*po;rough=np.sqrt(base**2+2*va).clip(0,.45).astype('f4');wetg=ground&(d<120);rough=np.where(wetg,rough,-1).astype('f4')
del sq,lum,gx,gy,nx,ny,va,A
# --- what the water mirrors: the lit street itself, the shop at its true brightness, lanterns separately
lights=L['lights'];phys=np.maximum(rad-lights,0)+L['short'].astype('f4')*(REFL-1)
full=WET.panorama_glow(pic,phys,L['glow'],4096)
Q=P+np.array([0,0,.01],'f4');seen=T.mirror(Q,N,view,rough,L['env'],full,pl.dist,pl.thick,40,0)
yl=seen@LUMA;calm=cv2.GaussianBlur(yl,(0,0),2.2);seen*=(np.minimum(np.minimum(yl,1.6*calm+.05),80)/np.maximum(yl,1e-4))[...,None]
print('mirror',time.time()-t0)
c=np.clip(-(view*N).sum(-1),.02,1);F=.0201+.9799*(1-c)**5;a2=np.maximum(rough,0)**2;share=F*2*c/(c+np.sqrt(a2+(1-a2)*c*c))
refl=seen*share[...,None]
half=(W//2,H//2);p2=cv2.resize(P,half,interpolation=0);up=np.zeros_like(p2);up[...,2]=1
for q in spots:
  way=q-P;r2=(way**2).sum(-1);l=way/np.sqrt(r2)[...,None];h=l-view;h/=np.linalg.norm(h,axis=-1,keepdims=True)
  nl=np.clip((N*l).sum(-1),0,1);nh=np.clip((N*h).sum(-1),0,1);vh=np.clip((h*l).sum(-1),0,1)
  a3=np.maximum(rough,.0)**2+(.1/np.sqrt(r2)/2)**2                 # the lamp is 20 cm wide
  Dg=a3/(np.pi*(nh*nh*(a3-1)+1)**2);Fh=.0201+.9799*(1-vh)**5
  V=.5/np.maximum(nl*np.sqrt(a3+(1-a3)*c*c)+c*np.sqrt(a3+(1-a3)*nl*nl),1e-4)
  vis=T.shine(p2,up,(q+np.random.default_rng(1).normal(size=(6,3))*.06).astype('f4'),.6,pl.dist,pl.blocks);vis=cv2.resize(cv2.GaussianBlur(vis,(0,0),1),(W,H))
  I=3500/(1.8*np.pi)
  refl+=(np.minimum(Dg*V*Fh,400)*nl*vis*I/r2*wetg)[...,None]*warm
alb=L['albedo'].astype('f4');film=np.where(wetg,1.,0)[...,None]
soaked=WET.darken(alb,np.ones((H,W),'f4'));soaked=soaked*(1-.25*po[...,None])
wet=soaked/np.pi*L['light'].astype('f4')*(1-share[...,None])+refl
edge=cv2.GaussianBlur(film.astype('f4'),(0,0),.8)[...,None]*(1-pic.sky[...,None])
res=rad*(1-edge)+wet*edge
print('ground cd/m2 dry',np.median((rad@LUMA)[wetg]),'wet',np.median((res@LUMA)[wetg]),'mirrored share',np.median(share[wetg]))
np.save(S+f'w/{out}.npy',np.minimum(res,6e4).astype('f2'))
cv2.imwrite(S+'lil/w_layers.jpg',np.hstack([cv2.resize(np.clip(q,0,1),(853,480))*255 for q in (po,np.maximum(rough,0)*2,(refl@LUMA)/6)]))
print('peak MB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024,time.time()-t0)
