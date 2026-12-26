# ruff: noqa
"""A photographed street view by night, without any number that belongs to one place.
usage: dark.py <folder>     (folder holds view.png, tiles.json, view.json and what look.py wrote)
view.json: file, lat, lon, taken (UTC or null), when (UTC), pano"""
import sys,os,json,time,cv2,numpy as np,resource
from datetime import datetime
import os; S = os.environ['LAB'] + '/'
from agentmap.core import Camera,LatLon
from agentmap.atmosphere import geometry as G,place as P,relight as R,trace as T,develop as D
from agentmap.atmosphere.place import Kind,GROUND,NORTH
from agentmap.atmosphere.sky import Sky,Air,Moon
from agentmap.atmosphere.sun import celestial
from agentmap.atmosphere.rays import *
from agentmap.atmosphere.detail import *
F=sys.argv[1].rstrip('/')+'/';t0=time.time();MB=lambda n:print(f'{n}: {time.time()-t0:.0f} s, peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024} MB',flush=True)
W,H=1920,1080;CH=2.2;KELVIN=2700.;info=json.load(open(F+'view.json'));tl=json.load(open(F+'tiles.json'));ABOUT={'altered':True,'is_an_observation':False,
 'networks':{'Depth Anything 3 Mono Large':'how far each pixel is, and where the sky is','EoMT Large (ADE20K)':'which material each area is','Grounding DINO tiny':'where window panes and street lamps are, in both panoramas','SAM 2.1 Hiera Base Plus':'their outlines','note':'They judge what is there. None of them makes a pixel.'},
 'measured':['position and size of every lamp, from two panoramas: lines of sight meet, sizes agree','how the panoramas stand to each other, from matching points'],
 'assumed':['every lamp burns: 2700 K, 3500 lumens, 8000 for flat heads above 6.5 m','camera 2.2 m above the ground','half of clear-sky daylight when the photo was taken','clear night sky'],
 'photo':{k:info.get(k) for k in ('id','taken','licence','by','asked','metres_from_place','looked_at','neighbours')},'shown_as':info.get('when')}
class Refused(Exception):pass
def refuse(why):
  json.dump(ABOUT|{'refused':why},open(F+'record.json','w'),indent=1);print('REFUSED:',why);sys.exit(3)
# ---------------------------------------------------------------- the place: shape and materials
L=json.load(open(S+'an/labels.json'));lut=np.zeros(256,'u1')
for i,n in L.items():
  for w in n.split(', '):
    if w in P.ADE:lut[int(i)]=P.ADE[w];break
if 'light' in info:LOOKED=info['light']
else:
  from daylight import features;LOOKED=features(cv2.imread(F+'pano.png'))
from choose import why_not
LIGHT=why_not(LOOKED)
if LIGHT and not os.environ.get('SHOW'):refuse(LIGHT)
cams={n:Camera(heading=v[0],pitch=v[1],hfov=v[2]) for n,v in tl.items() if n!='pano'};hero=cams['hero'];pc=Camera(heading=tl['pano'][0],projection='equirectangular')
hk=lut[np.load(F+'hero_seg.npz')['label']];tiles=[];K=[]
def calmer(z,sky):
  """Takes the ripple of the depth network out. On every flat surface 1/z is linear in the picture, so blurring it moves no
  wall; where the blur would move anything by more than a percent there is an edge, and it stays."""
  g=1/np.maximum(z,1e-6);w=(sky<.3).astype('f4')
  for sig in (z.shape[1]/215,z.shape[1]/107):
    s=cv2.GaussianBlur(g*w,(0,0),sig)/np.maximum(cv2.GaussianBlur(w,(0,0),sig),1e-3);n=int(2*sig)|1;off=cv2.dilate(cv2.GaussianBlur(abs(s-g)/g,(0,0),1.5),np.ones((n,n)));t=cv2.GaussianBlur(np.clip((.022-off)/.01,0,1),(0,0),sig/2)*w;g=g*(1-t)+s*t
  return 1/g
for n,cam in cams.items():
  z=np.load(F+n+'_depth.npz');d=z['depth'].astype('f4');d=calmer(d,z['sky']).astype('f4')
  if n=='hero':kd=hk
  else:
    im=cv2.imread(F+n+'.png')[...,::-1].astype('f4');im=cv2.GaussianBlur(cv2.resize(im,d.shape[::-1],interpolation=cv2.INTER_AREA),(0,0),3);green=im[...,1]-im[...,[0,2]].max(-1)>.03*im.mean(-1)+1
    r=rays(cam,d.shape[1],d.shape[0]);nn=G.normals(r*(d/G._slant(cam,r))[...,None],r)
    kd=np.where(z['sky']>.5,Kind.SKY,np.where((nn[...,2]>.9)&(r[...,2]<-.1),Kind.ROAD,np.where(green,Kind.PLANT,Kind.BUILDING))).astype('u1')
  kk=cv2.resize(kd,d.shape[::-1],interpolation=0);sky=(z['sky']>.3)&((kk==Kind.SKY)|(z['sky']>.8))
  tiles.append(G.DepthTile(cam,d,sky,np.isin(kk,(Kind.ROAD,Kind.PAVING))));K.append((cam,kd))
try:dist,own=G.fuse(tiles,pc,4096,2048,CH,first=0)
except Exception as e:refuse(str(e))
dh=own[0];del own,tiles
px=lambda w:w/(2*np.tan(np.radians(hero.hfov/2)))
# ---------------------------------------------------------------- lanterns: found by a detector, checked by their size and height
found=json.load(open(F+'found.json'));z=np.load(F+'outlines.npz');OW,OH=2560,1440;Hd,Wd=dh.shape;lamps=[]
mask=lambda i:np.unpackbits(z['masks'][i],axis=-1)[:,:OW].astype(bool)
kbig=cv2.resize(hk,(OW,OH),interpolation=0);vb=lambda x,y:(lambda q:q/np.linalg.norm(q))(rays(hero,OW,OH)[int(np.clip(y,0,OH-1)),int(np.clip(x,0,OW-1))]) if False else None
def ray(cam,x,y,w,h):
  q=rays(cam,65,65*h//w|1);hh,ww=q.shape[:2];v=sample(q,np.array([[x/w*ww-.5]],'f4'),np.array([[y/h*hh-.5]],'f4'))[0,0];return v/np.linalg.norm(v)
HEAD=.8   # metres: usual size of a lantern or lamp head (assumed)
def headbox(m,box,which=0):
  """Where the light is: on a mast its top, on an arm the far end of the arm. m: outline or None."""
  x0,y0,x1,y1=box[:4]
  if m is not None:
    a,b=max(int(x0)-3,0),max(int(y0)-3,0);ys,xs=np.nonzero(m[b:int(y1)+4,a:int(x1)+4])
  if m is None or len(xs)<12:
    if which:return None
    h=min(y1-y0,1.25*(x1-x0)) if y1-y0>1.7*(x1-x0) else y1-y0;return [x0,y0,x1,y0+h]
  xs=xs+a;ys=ys+b;x0,x1=np.percentile(xs,[.5,99.5]);y0,y1=np.percentile(ys,[.3,99.7]);wd,ht=x1-x0+1,y1-y0+1
  if ht<1.2*wd:return None if which else [x0,y0,x1,y1]
  low=ys>y0+.55*ht;px0=np.median(xs[low]) if low.sum()>5 else (x0+x1)/2;pw=max(low.sum()/(.45*ht),1.)
  # A leaning mast: the middle line of its lower part, carried on upwards.
  k=np.polyfit(ys[low],xs[low],1) if low.sum()>20 else (0,px0);k=(np.clip(k[0],-.3,.3),px0-np.clip(k[0],-.3,.3)*np.median(ys[low]) if low.sum() else px0)
  top=ys<y0+.4*ht;away=xs-(k[0]*ys+k[1]);arm=[np.percentile(-away[top],99),np.percentile(away[top],99)];side=int(arm[1]>arm[0]);L=arm[side]
  if min(arm)>2.5*pw and min(arm)>.5*max(arm):   # two arms: a head at each end
    side=side^which;L=arm[side];e=away if side else -away;g=top&(e>max(.55*L,1.2*pw));return [xs[g].min(),ys[g].min(),xs[g].max(),ys[g].max()]
  if which:return None
  if L>2.5*pw and L>1.8*max(arm[1-side],pw/2):
    e=away if side else -away;g=top&(e>max(.62*L,1.2*pw));return [xs[g].min(),ys[g].min(),xs[g].max(),ys[g].max()]
  g=ys<y0+max(1.25*min(wd,4*pw),3);return [xs[g].min(),y0,xs[g].max(),ys[g].max()]
def place_lamp(cam,box,m,w,h,depth,f,which=0):
  """Position of the head, or why not."""
  if m is None:X0,Y0,X1,Y1=box[:4]
  else:
    ys,xs=np.nonzero(m);X0,X1=np.percentile(xs,[1,99]);Y0,Y1=np.percentile(ys,[.5,99.5])
  hb=headbox(m,box,which)
  if hb is None:return None,''
  x0,y0,x1,y1=hb;tall=(Y1-Y0)/max(min(x1-x0,X1-X0),1)
  slant=lambda v:v@ray(cam,w/2,h/2,w,h);head=(y0+y1)/2
  footx=np.median(xs[ys>Y1-.1*(Y1-Y0)]) if m is not None else (X0+X1)/2
  c=ray(cam,(x0+x1)/2,head,w,h);foot=ray(cam,footx,Y1,w,h)
  size=max(x1-x0,min(y1-y0,1.7*(x1-x0)),1);v=c;prior=HEAD*f/size/slant(v)
  if tall>3 and foot[2]<-.02 and CH/-foot[2]<60:   # the whole post is seen: where it stands gives its distance
    d=CH/-foot[2]*np.hypot(foot[0],foot[1])/np.hypot(v[0],v[1]);how='foot of its post on the ground'
  else:
    a,b=int(x0*depth.shape[1]/w),int(x1*depth.shape[1]/w)+1;e,g=int(y0*depth.shape[0]/h),int(y1*depth.shape[0]/h)+1;q=depth[max(e,0):g,max(a,0):b];q=q[q<200]
    net=np.percentile(q,30) if q.size>3 else prior
    d=np.sqrt(net*prior) if .45<net/prior<2.2 else None;how='between its size and the depth network'
    if d is None:
      if q.size<.6*max((g-e)*(b-a),1) or net>prior:d=prior;how='its usual size'
      else:return None,f'size does not fit the distance ({size*net/f:.1f} m)'
  p=v*d;real=size*d*slant(v)/f
  if not .25<real<1.9:return None,f'{real:.1f} m is no lamp'
  if not 3.4<p[2]+CH<13:return None,f'{p[2]+CH:.1f} m above the ground'
  if d>90:return None,'too far'
  return dict(flat=bool(y1-y0<.5*(x1-x0)),p=p,how=how,size=real,head=head,box=[x0,y0,x1,y1]),''
NAMES=np.array([L.get(str(i),'?').split(',')[0] for i in range(256)]);big=cv2.resize(np.load(F+'hero_seg.npz')['label'],(OW,OH),interpolation=0)
from_view=[b for b in found['lamp']];n0=len(found['window'])
for i,b in enumerate(from_view):
  m=mask(n0+i);both=m.any() and (NAMES[big[m]]=='streetlight').mean()>.5   # both networks say street light: a fainter find is enough
  if b[4]<(.2 if both else .27) or (b[2]-b[0])*(b[3]-b[1])>.05*OW*OH:continue
  bb=np.zeros_like(m);g=.1*max(b[2]-b[0],b[3]-b[1])+3;bb[max(int(b[1]-g),0):int(b[3]+g),max(int(b[0]-g),0):int(b[2]+g)]=1
  inside=(m&bb).sum()/max(m.sum(),1);fill=(m&bb).sum()/max((b[2]-b[0])*(b[3]-b[1]),1);k=np.bincount(kbig[m&bb],minlength=14)/max((m&bb).sum(),1)
  if inside<.7 or not .06<fill<1.05:print('outline does not fit',[int(x) for x in b[:4]],round(inside,2),round(fill,2));continue
  if k[Kind.VEHICLE]+k[Kind.PERSON]+k[Kind.CLOTH]+k[Kind.GLASS]+k[Kind.PLANT]>.6:print('other thing',[int(x) for x in b[:4]],k.round(2));continue
  # A patch of bright sky is not a lamp.
  if (kbig[m]==Kind.SKY).mean()>.75 and fill>.6 and b[4]<.4:print('sky',[int(x) for x in b[:4]]);continue
  for which in (0,1):
    q,why=place_lamp(hero,b,m&bb,OW,OH,dh,px(OW),which)
    if q is None:
      if why:print('no lamp',[int(x) for x in b[:4]],why)
      continue
    lamps.append(q|dict(score=b[4]*min(1,inside),mask=i,cam='view'))
from pathlib import Path
z2=np.load(F+'outlines2.npz') if Path(F+'outlines2.npz').exists() else None
def other(kind,j,w):return None if z2 is None else np.unpackbits(z2[kind][j],axis=-1)[:,:w].astype(bool)
for jj,(i,*b,sc) in enumerate(found['round']):
  cam=cams[f'r{i}'];w,h=504,616;v=ray(cam,(b[0]+b[2])/2,(b[1]+b[3])/2,w,h);x,y=project(hero,W,H,v[None].astype('f4'))
  if (b[2]-b[0])*(b[3]-b[1])>.05*w*h:continue
  if np.isfinite(x[0]) and 0<x[0]<W and 0<y[0]<H:continue
  r=rays(cam,w//4,h//4);u,vv=project(pc,dist.shape[1],dist.shape[0],r);dep=sample(dist,u,vv,wrap=True,how=0)*(r@ray(cam,w/2,h/2,w,h))
  q,why=place_lamp(cam,b,other('round',jj,w),w,h,dep,w/2)
  if q:lamps.append(q|dict(score=sc*.9,mask=None,cam=f'r{i}'))
def once(lamps):
  """Each lamp once: of several finds in one direction the best confirmed one."""
  keep=[]
  for q in sorted(lamps,key=lambda q:(q.get('cost',9),-q['score'])):
    u=q['p']/np.linalg.norm(q['p'])
    if all(u@(o['p']/np.linalg.norm(o['p']))<np.cos(np.radians(3.5 if q['cam']!='view' or o['cam']!='view' else max(1.,np.degrees(.6*max(o['size'],q['size'])/np.linalg.norm(o['p']))))) and np.linalg.norm(q['p']-o['p'])>1.2 for o in keep):keep.append(q)
  return sorted(keep,key=lambda q:np.linalg.norm(q['p']))[:16]

NEAR=info.get('neighbours') or [];
def sizes(box,cam,w):   # middle of the head and its width as an angle
  x0,y0,x1,y1=box;return max(x1-x0,min(y1-y0,1.7*(x1-x0)))
def second(q):
  """The same lamp in the panorama a few metres on: the two lines of sight must meet, and its size must fit both distances."""
  u=q['p']/np.linalg.norm(q['p']);far=np.linalg.norm(q['p']);best=None
  for jj,(i,x0,y0,x1,y1,sc),which in ((a,b,c) for a,b in enumerate(found.get('near',[])) for c in (0,1)):
    if not POSE[i//10]:continue
    TURN,b=POSE[i//10][:2];cam=Camera(heading=(NEAR[i//10]['heading']+36*(i%10))%360,pitch=20,hfov=50);w,h=560,700;f=w/2/np.tan(np.radians(25))
    if (x1-x0)*(y1-y0)>.08*w*h:continue
    hb=headbox(other('near',jj,w),[x0,y0,x1,y1],which)
    if hb is None:continue
    x0,y0,x1,y1=hb;head=(y0+y1)/2;v0=ray(cam,(x0+x1)/2,head,w,h);v=TURN@v0
    c=u@v;par=np.degrees(np.arccos(np.clip(c,-1,1)))
    if par<5:continue
    A=np.array([[1,-c],[c,-1]]);d,e=np.linalg.solve(A,[u@b,v@b])
    if not(3<d<60 and 2<e<70):continue
    miss=np.linalg.norm(u*d-(b+v*e));off=np.degrees(np.arctan(miss/min(d,e)))
    s0=q['size']/far*d;s1=max(x1-x0,min(y1-y0,1.7*(x1-x0)),1)*e*(v0@ray(cam,w/2,h/2,w,h))/f;r=abs(np.log(s0/s1));g=abs(np.log(d/far))
    if os.environ.get('WHY') and off<8 and g<1.2:print('   try',i,[int(x0),int(y0),int(x1),int(y1)],'d %.1f/%.1f e %.1f off %.1f par %.1f size %.2f/%.2f'%(d,far,e,off,par,s0,s1))
    if off<1.3+4/max(min(d,e),4) and r<np.log(1.7)+4/max(x1-x0,4) and g<np.log(1.8):
      cost=off/4+r/.53+g/.59
      if best is None or cost<best[0]:best=(cost,d,s0,off,par,sc)
  return best
from align import align
open_=[];POSE=[align(F,cams,n,10*k) for k,n in enumerate(NEAR)];ABOUT['recorded_heading_turned_round']=any(p[3] for p in POSE if p);good=[]
for q in lamps:
  o=second(q);say='not seen from the second panorama' if any(POSE) else 'no usable second panorama';name=None
  if q['mask'] is not None:
    x0,y0,x1,y1=q['box'];m=mask(n0+q['mask']);t=big[int(y0):int(y1)+1,int(x0):int(x1)+1][m[int(y0):int(y1)+1,int(x0):int(x1)+1]];name=str(NAMES[np.bincount(t,minlength=256).argmax()]) if t.size else None
  if name in('clock','signboard','traffic light','awning','flag','tree','person','car','bus','truck','poster'):o=None;say='the materials network calls it: '+name
  if o:
    p=q['p']/np.linalg.norm(q['p'])*o[1];z0=p[2]+CH
    if not .25<o[2]<1.6:o=None;say=f'measured size is not that of a lamp'
    elif not 3<z0<13:o=None;say=f'measured height {z0:.1f} m is not that of a lamp'
  if o:print('confirmed',q['cam'],'distance %.1f -> %.1f'%(np.linalg.norm(q['p']),o[1]),'size %.2f'%o[2],'miss %.1f parallax %.0f'%o[3:5],name);good.append(q|dict(p=p,size=o[2],cost=float(o[0]),how='two panoramas',also=name))
  else:
    if q['cam']=='view' and name=='streetlight' and q['score']>.33 and np.linalg.norm(q['p'])<45:open_.append(q)
    print('dropped',q['cam'],[int(x) for x in q['box']] if q['mask'] is not None else np.round(q['p'],1),'%.2f'%q['score'],say,name)
lamps=once(good)
# A lamp both networks see, whose place is not confirmed, would stand dark in a lit street.
open_=[q for q in open_ if all(q['p']@o['p']/np.linalg.norm(q['p'])/np.linalg.norm(o['p'])<np.cos(np.radians(4)) for o in lamps if o['cam']=='view')]
if open_ and os.environ.get('STOP')!='lamps' and not os.environ.get('SHOW'):refuse('a street lamp can be seen whose place could not be confirmed by a second panorama: it would stand dark in a lit street')
if open_:print('OPEN',len(open_))
if os.environ.get('STOP')=='lamps':sys.exit()
if not lamps and not os.environ.get('SHOW'):refuse('no street lamp confirmed by a second panorama: nothing is known that could light this street at night')
for q in lamps:print('lamp',q['cam'],np.round(q['p'],1),'dist %.1f'%np.linalg.norm(q['p']),'size %.2f'%q['size'],q['how'],'%.2f'%q['score'])
# ---------------------------------------------------------------- put together
for q in lamps:
  far=np.linalg.norm(q['p'])
  for cam,dd in ((pc,dist),(hero,dh)):
    r=rays(cam,dd.shape[1],dd.shape[0]);near=(r@(q['p']/far).astype('f4')>np.cos(np.arctan(.75*q['size']/far)))&(dd<G.FAR)&(dd>.4*far)&(dd<3*far)
    if q['mask'] is not None and cam is hero:near&=cv2.dilate(cv2.resize(mask(n0+q['mask']).astype('u1'),dd.shape[::-1],interpolation=0),np.ones((3,3)))>0
    dd[near]=far
kind=np.zeros(dist.shape,'u1');best=np.zeros(dist.shape,'f4');dr=rays(pc,4096,2048)
for j,(cam,kd) in enumerate(K):
  h,w=kd.shape;x,y=project(cam,w,h,dr);ok=(x>0)&(x<w-1)&(y>0)&(y<h-1);x=np.where(ok,x,0);y=np.where(ok,y,0)
  b=np.where(ok,np.minimum(np.minimum(x,w-1-x)/w,np.minimum(y,h-1-y)/h)+(j==0),0);v=sample(kd,x,y,how=0);kind=np.where(b>best,v,kind);best=np.maximum(best,b)
del dr,best,x,y,ok,b,v
kind[dist>=G.FAR]=Kind.SKY;kind[(kind==Kind.SKY)&(dist<G.FAR)]=Kind.OTHER
raw=to_linear(cv2.imread(F+'pano.png')[...,::-1]);pl=P.understand(raw,pc,dist,kind,CH);del raw;print('exposure',round(pl.exposure,3));MB('place')
c0=celestial(LatLon(lat=info['lat'],lon=info['lon']),datetime.fromisoformat(info['taken'])) if info.get('taken') else None
from datetime import timedelta
def findsun():
  """Is there hard sunlight in the photo, and from where? Shadows cast by the shape of the place are compared with the photo,
  for the recorded time and up to three hours either way, because recorded clocks are often off."""
  P0=cv2.resize(pl.points,(256,128),interpolation=0);N0=cv2.resize(pl.normals,(256,128),interpolation=0);kd=cv2.resize(pl.kind,(256,128),interpolation=0);b=cv2.resize(pl.before,(256,128),interpolation=0)@LUMA;f=cv2.resize(pl.photo,(256,128),interpolation=0)@LUMA
  ds=np.linalg.norm(P0,axis=-1);m=np.isin(kd,(Kind.BUILDING,Kind.ROAD,Kind.PAVING))&(ds<50)&(b>.03)&(f>.004)&(P0[...,2]>-3);a=np.log(np.maximum(f/pl.exposure*np.pi/b,1e-3));best=(0,)
  grp=np.where(kd==Kind.BUILDING,0,1)
  if c0 is None:times=[]
  else:times=[datetime.fromisoformat(info['taken'])+timedelta(minutes=15*i) for i in range(-12,13)]
  for t in times:
    q=celestial(LatLon(lat=info['lat'],lon=info['lon']),t)
    if q.sun_elevation<4:continue
    az,e=np.radians(q.sun_azimuth),np.radians(q.sun_elevation);v=np.array([np.sin(az)*np.cos(e),np.cos(az)*np.cos(e),np.sin(e)])
    see=T.shine(P0,N0,v[None].astype('f4'),0.,pl.dist,pl.blocks)*np.maximum(N0@v,0);x=np.log1p(3*see/b);x2=a.copy()
    cs=[];ws=[]
    for g in (0,1):
      w=m&(grp==g)
      if w.sum()<150 or x[w].std()<.15:continue
      cs.append(np.corrcoef(x[w],a[w])[0,1]);ws.append(w.sum())
    if cs:
      co=np.average(cs,weights=ws)
      if co>best[0]:best=(co,t,v,q)
  if best[0]==0:return None
  co,t,v,q=best;see=T.shine(P0,N0,v[None].astype('f4'),0.,pl.dist,pl.blocks)*np.maximum(N0@v,0);w=see>.1;up=[]
  # strength: how much brighter the same material is where the sun reaches it
  for s in np.geomspace(.2,12,30):
    k=np.log(f/pl.exposure*np.pi/(b+s*see));d=[abs(np.median(k[m&(grp==g)&w])-np.median(k[m&(grp==g)&(see<=0)])) for g in (0,1) if (m&(grp==g)&w).sum()>80 and (m&(grp==g)&(see<=0)).sum()>80];up.append(np.mean(d) if d else 9)
  return dict(match=float(co),strength=float(np.geomspace(.2,12,30)[int(np.argmin(up))]),time=t,vector=v,elevation=q.sun_elevation,azimuth=q.sun_azimuth)
SUN=findsun();print('sun',{k:(v if not isinstance(v,float) else round(v,2)) for k,v in (SUN or {}).items() if k!='vector'});MB('sun sought')
if os.environ.get('STOP')=='sun':sys.exit()
HARD=bool(SUN and SUN['match']>.28);TINT=np.array([1.1,1,.82],'f4')
if HARD and os.environ.get('SUNFIX','1')=='1':
  add=T.shine(pl.points,pl.normals,R.sun_disc(SUN['vector'],4),0.,pl.dist,pl.blocks)*np.maximum(pl.normals@SUN['vector'],0)*SUN['strength'];old=pl.before.copy();pl.before=(pl.before+add[...,None]*TINT).astype('f4')
  g=np.median(((pl.before@LUMA)/(old@LUMA+1e-3))[(pl.kind.shape[0]>0)&(old.mean(-1)>.05)]);print('exposure corrected by',round(float(g),2));pl.exposure/=1;pl.albedo=np.clip(pl.albedo*old/np.maximum(pl.before,.02),.01,.9).astype('f4');del old,add
im=to_linear(cv2.resize(cv2.imread(F+'view.png')[...,::-1],(W,H),interpolation=cv2.INTER_AREA));kh=np.where(cv2.resize((dh>=G.FAR).astype('u1'),hk.shape[::-1],interpolation=0)>0,Kind.SKY,np.where(hk==Kind.SKY,Kind.OTHER,hk)).astype('u1')
# Is the photo lit by a hard sun? Its shadows are in the picture and would stay there at night.
pic=R.take_apart(im,hero,pl,dh,kh);del im;MB('apart')
# Walls are flat over a hand's breadth; what the depth network ripples there is not in the street.
# Second, wider pass for house walls only: the network's own grid is 14 of its pixels wide, 21 of ours.
for wide in (W/160,W/64):
  sm=np.stack([cv2.GaussianBlur(pic.normals[...,i],(0,0),wide) for i in range(3)],-1);ln=np.linalg.norm(sm,axis=-1,keepdims=True);sm/=ln+1e-9
  calm=np.clip(((sm*pic.normals).sum(-1,keepdims=True)-(.93 if wide<W/100 else .86))/.05,0,1)*np.clip((ln-(.97 if wide<W/100 else .93))/.02,0,1)*(1 if wide<W/100 else (pic.kind==Kind.BUILDING)[...,None]);pic.normals=(pic.normals*(1-calm)+sm*calm).astype('f4');pic.normals/=np.linalg.norm(pic.normals,axis=-1,keepdims=True)+1e-9;del sm,calm,ln
if HARD and os.environ.get('SUNFIX','1')=='1':
  hf=(W//2,H//2);a,b=(cv2.resize(q,hf,interpolation=0) for q in (pic.points,pic.normals));add=T.shine(a,b,R.sun_disc(SUN['vector'],4),0.,pl.dist,pl.blocks)*np.maximum(b@SUN['vector'],0)*SUN['strength']
  pic.before=(pic.before+cv2.resize(cv2.GaussianBlur(add,(0,0),1.2),(W,H))[...,None]*TINT).astype('f4');del a,b,add
ph=cv2.resize(cv2.imread(F+'view.png'),(W,H),interpolation=cv2.INTER_AREA).min(-1);BURNT=float(((ph>247)&(pic.sky<.02)).sum()/max((pic.sky<.02).sum(),1));print('burnt out',round(BURNT,3))
WHY=[w for w,t in ((LIGHT,LIGHT),('hard sun: its shadows stay in the picture',HARD),(f'{BURNT:.0%} of the surfaces are burnt out white: nothing is left of them to light',BURNT>.05)) if t]
if WHY and not os.environ.get('SHOW'):refuse('; '.join(WHY))
# Daylight when the photo was taken: clear-sky law halved for an unknown cloud (assumed).
el=max(c0.sun_elevation,6.) if c0 else 35.;DAY=(.9 if HARD else .5)*133000*np.sin(np.radians(el))**1.15;print('daylight',round(DAY),'lux, sun at',round(el,1))
g=np.isin(pic.kind,(Kind.ROAD,Kind.PAVING))&(np.linalg.norm(pic.points,axis=-1)<25);alb=np.pi*(pic.own@LUMA)/pl.exposure/np.maximum(pic.before@LUMA,.05)
if g.sum()<5000:refuse('hardly any ground in the view')
q=cv2.resize(np.where(g,alb,np.nan).astype('f4'),(240,135),interpolation=0);q=q[np.isfinite(q)];hist,ed=np.histogram(np.log(np.clip(q,.01,3)),40,(np.log(.01),np.log(3)))
def two(v):
  """Split into dark and light: distance in stops and how clean the split is (Otsu)."""
  v=np.sort(v);n=len(v);cs=np.cumsum(v);i=np.arange(1,n);a=cs[:-1]/i;b=(cs[-1]-cs[:-1])/(n-i);bw=i*(n-i)/n**2*(a-b)**2;k=bw.argmax();return (b[k]-a[k])/np.log(2),bw[k]/v.var(),min(k+1,n-k-1)/n
sun=two(np.log(np.clip(q,.01,3)));print('sun on the ground: stops %.2f, clean %.2f, smaller part %.2f'%sun)
# ---------------------------------------------------------------- the night
when=datetime.fromisoformat(info['when']);c=celestial(LatLon(lat=info['lat'],lon=info['lon']),when)
sky=Sky(c.sun_azimuth,c.sun_elevation,Air(light_pollution=.008,cloud_cover=0),moon=Moon(azimuth=c.moon_azimuth,elevation=c.moon_elevation,phase_angle=float(np.degrees(np.arccos(2*c.moon_illuminated_fraction-1))),distance_km=c.moon_distance_km))
env=sky.environment(1024,sun=False).astype('f4');warm=D.blackbody(KELVIN).astype('f4');MB('sky')
dep=dict(P.DEPTH_OF);dep[Kind.THIN]=.3;pl.thick=np.array([dep[Kind(i)] for i in range(len(Kind))],'f4')[pl.kind]
r=rays(NORTH,4096,2048)
for q in lamps:
  far=np.linalg.norm(q['p']);pl.thick[(r@(q['p']/far).astype('f4')>np.cos(np.arctan(.9*q['size']/far)))&(pl.dist<100)&(abs(pl.dist-far)<.25*far)]=0
del r
pl.blocks=np.where(np.isin(pl.kind,GROUND),0,pl.thick).astype('f4')
lum=lambda q:8000. if q['flat'] and q['p'][2]+CH>6.5 else 3500.
for q in lamps:q['p']=q['p'].astype('f4');q['lm']=lum(q)
sources=[R.Lamp(q['p']-np.array([0,0,.1],'f4'),q['lm'],warm,cutoff=88.,radius=.1) for q in lamps]
# ---------------------------------------------------------------- lit panes: brighter than what the glass can mirror of the day
view=rays(hero,W,H);cloth=pic.kind==Kind.CLOTH;qs=(W//3,H//3);dayglow=pl.albedo/np.pi*pl.before*DAY
small=lambda a:cv2.resize(a,qs,interpolation=0)
pts,nrm,vw=small(pic.points),small(pic.normals),rays(hero,*qs);panes=np.zeros((H,W),bool);boxes=found['window'];allm=[]
for i in range(n0):
  m=cv2.resize(mask(i).astype('u1'),(W,H),interpolation=cv2.INTER_AREA)>0;b=np.array(boxes[i][:4])*W/OW;bb=np.zeros_like(m);bb[int(b[1]):int(b[3])+2,int(b[0]):int(b[2])+2]=1;m&=bb
  if m.sum()<60 or cloth[m].mean()>.12 or np.isin(pic.kind[m],(Kind.SKY,Kind.VEHICLE,Kind.ROAD,Kind.PAVING,Kind.PERSON)).mean()>.4:continue
  m=cv2.morphologyEx(m.astype('u1'),cv2.MORPH_CLOSE,np.ones((5,5)))>0;allm.append(m);panes|=m
for m in sorted(allm,key=lambda m:-m.sum()):
  n=np.median(pic.normals[m][::7],0);n/=np.linalg.norm(n)+1e-9;pic.normals[m]=n
nrm=small(pic.normals)
if os.environ.get('STOP')=='panes':PANESTOP=1
def metres2(m):   # true size of what is outlined
  p=pic.points[m][::11];d=np.linalg.norm(p,axis=-1);return m.sum()*float(np.median(d))**2/px(W)**2/max(abs(float((p[len(p)//2]/d[len(p)//2])@pic.normals[m][0])),.2)
val=pic.own/pl.exposure*DAY
sm=cv2.dilate(small(panes.astype('u1')),np.ones((3,3)))>0
ref=T.mirror(pts,nrm,vw,np.where(sm,.02,-1).astype('f4'),(P.overcast(256)*DAY).astype('f4'),dayglow.astype('f4'),pl.dist,pl.thick,8,0)
cos=np.clip(-(vw*nrm).sum(-1),0,1);ref*=np.minimum(2*(.04+.96*(1-cos)**5),.9)[...,None]
wt=cv2.GaussianBlur(sm.astype('f4'),(0,0),3)[...,None]+1e-3;ref=cv2.resize(cv2.GaussianBlur(ref,(0,0),3)/wt,(W,H))
lit=np.zeros((H,W),'f4');T0=max(12.,.005*DAY);say=[]
for m in allm:
  e=(val@LUMA)[m]-(ref@LUMA)[m];med,hi=np.percentile(e,[50,85]);col=np.median(val[m],0);warmth=col[0]/max(col[2],1e-3)
  # A room by day is lit through its own window: only a few thousandths of the daylight come back out.
  # Yellow stone is warm by day too: a lit pane is warmer than the wall it sits in.
  ring=(cv2.dilate(m.astype('u1'),np.ones((41,41)))>0)&~panes&(pic.sky<.02);rc=np.median(val[ring],0) if ring.sum()>200 else np.ones(3);wall=rc[0]/max(rc[2],1e-3)
  rm=np.median((ref@LUMA)[m]);ok=med<900 and warmth>1.3*wall and ((warmth>2 and med>.5*T0 and hi>1.5*T0 and (warmth>5 or (med<.02*DAY and med>3*rm))) or (warmth>1.45 and T0<med<.025*DAY and hi>2.2*T0 and med>2.5*rm));say.append((bool(ok),m.sum(),med,hi,warmth,np.median((ref@LUMA)[m]),wall))
  if ok:lit=np.maximum(lit,m)
print('threshold',T0);[print('LIT',*(np.round(np.array(q,float),2))) for q in say if q[0]];[print('pane',*(np.round(np.array(q,float),2))) for q in sorted(say,key=lambda q:-q[1])[:22]]
# No single pane is larger than about 6 square metres: gates, garage doors and whole fronts are no mirrors.
panes=np.zeros((H,W),bool)
for m,q in zip(allm,say):
  if q[0] or metres2(m)<6:panes|=m
  else:print('too large for glass %.0f m2'%metres2(m))
if os.environ.get('STOP')=='panes':sys.exit()
lit=cv2.GaussianBlur(lit,(0,0),.7);lit*=(1-pic.sky)
own=np.maximum(val-ref,.12*val)*(lit>.004)[...,None];y=np.maximum(own@LUMA,1e-4)[...,None];w0=cv2.GaussianBlur(y[...,0]*lit,(0,0),2.6)[...,None]
own=(y*cv2.GaussianBlur(own*lit[...,None],(0,0),2.6)/np.maximum(w0,1e-3))*(lit>.004)[...,None]
del val,ref,dayglow;MB('panes');shown=(lit>.9).sum();print('lit',lit.mean(),'panes',len(allm))
if not lamps and shown<400:refuse('no street lamp and no lit window found: nothing is known that could light this street at night')
emitown=(own*lit[...,None]).astype('f4');gh,gw=pl.albedo.shape[:2];v=rays(NORTH,gw,gh);x,y=project(hero,W,H,v);ins=(x>0)&(x<W-1)&(y>0)&(y<H-1);k=px(W)*2*np.pi/gw
emit=np.where(ins[...,None],sample(cv2.GaussianBlur(emitown,(0,0),k/2),np.where(ins,x,0),np.where(ins,y,0)),0).astype('f4')
edge=cv2.dilate((pic.sky>.03).astype('u1'),np.ones((5,5)))*(pic.sky<.97)*(pic.kind!=Kind.BUILDING)
gr=np.minimum(pic.own@LUMA,.05*pl.exposure/np.pi*np.maximum(pic.before.mean(-1),.1))[...,None]*np.array([1,.97,.92],'f4');pic.own=np.where((edge>0)[...,None],gr,pic.own).astype('f4')
# Leaves at the rim of a crown are mixed with bright sky in the photo: they take the colour of the leaves beside them.
plant=(pic.kind==Kind.PLANT)
if plant.any():
  inner=(plant&(edge==0)).astype('f4');wi=cv2.GaussianBlur(inner,(0,0),W/150)[...,None];leaf=cv2.GaussianBlur(pic.own*inner[...,None],(0,0),W/150)/np.maximum(wi,1e-3);pic.own=np.where((plant&(edge>0))[...,None]&(wi>.02),.8*leaf,pic.own).astype('f4')
pic.photo=pic.own;ltex=pic.own@LUMA
light=R.Light(env,lamps=sources);lay=R.relight(pic,light,emit);MB('relit')
body=np.minimum(lay.pop('albedo'),.8);hy=lay['hard']@LUMA;e=lay['hard']*np.minimum(1,150/np.maximum(hy,1e-3))[...,None]+lay['soft'];del hy;del lay['place'],lay['hard'],lay['soft'];pic.own=pic.before=None
D0=np.log(np.clip(np.linalg.norm(pic.points,axis=-1),.5,1e3)).astype('f4');jump=cv2.dilate(cv2.dilate(D0,np.ones((3,3)))-cv2.erode(D0,np.ones((3,3))),np.ones((5,5)))>.12
TORN=float(jump[pic.sky<.5].mean());print('edges in depth, share of the surfaces %.3f, of plants %.3f, plants %.3f'%(TORN,float(jump[pic.kind==Kind.PLANT].mean()) if (pic.kind==Kind.PLANT).any() else 0,float((pic.kind==Kind.PLANT).mean())))
if TORN>.13 and not os.environ.get('SHOW'):refuse(f'bare branches or thin things in front of {TORN:.0%} of the view: they cannot be cut out cleanly')
if plant.any():   # a crown is a cloud of leaves, lit softly, not a wall with holes
  dz=np.clip(np.linalg.norm(pic.points,axis=-1),0,200);far=plant&(pic.sky<.97);acc=np.zeros_like(e);ww=np.zeros(e.shape[:2]+(1,),'f4')
  for lo,hi in ((0,6),(6,12),(12,22),(22,40),(40,201)):   # crowns at different distances do not share their light
    q=(far&(dz>=lo)&(dz<hi)).astype('f4')
    if q.sum()<50:continue
    b=cv2.GaussianBlur(q,(0,0),W/70)[...,None];l=cv2.GaussianBlur(e*q[...,None],(0,0),W/70)/np.maximum(b,1e-3);acc+=l*q[...,None];ww+=q[...,None]
  # Bare twigs let the wall behind them through: too bright for leaves, with a wall beside. There the wall's own light counts.
  yb=body@LUMA;g=plant.astype('f4');bright=cv2.GaussianBlur(yb*g,(0,0),W/160)/np.maximum(cv2.GaussianBlur(g,(0,0),W/160),1e-3);wall=((~plant)&(pic.sky<.05)&(yb>.12)&(np.isin(pic.kind,(Kind.BUILDING,Kind.OTHER)))).astype('f4')
  ww2=cv2.GaussianBlur(wall,(0,0),W/28);through=np.clip((bright-.14)/.08,0,1)*np.clip((ww2-.04)/.08,0,1)*g;through=cv2.GaussianBlur(through,(0,0),W/400)*g;el=cv2.GaussianBlur(e*wall[...,None],(0,0),W/28)/np.maximum(ww2,1e-3)[...,None]
  e=np.where(ww>0,acc*(1-through[...,None])+el*through[...,None],e).astype('f4');jump&=~plant;body*=(through+(1-through)*np.where(plant,np.minimum(1,.16/np.maximum(yb,1e-3)),1))[...,None];del wall,ww2,through,el,bright,g
del acc,ww,dz,far
yb=body@LUMA;mid=cv2.medianBlur((np.clip(yb,0,1)*255).astype('u1'),13).astype('f4')/255;ye=e@LUMA;me=cv2.medianBlur((np.clip(ye/80,0,1)*255).astype('u1'),25).astype('f4')/255*80
e*=np.where(jump,np.minimum(1,1.1*me/np.maximum(ye,1e-3)),1)[...,None];body*=np.where(jump,np.minimum(1,1.15*mid/np.maximum(yb,1e-3)),1)[...,None];del jump,ye,me,yb,mid
# Dark panes mirror the street by night.
glass=panes&(lit<.05)&~cloth;glass=cv2.GaussianBlur(cv2.medianBlur(glass.astype('u1'),7).astype('f4'),(0,0),1.)[...,None]
place=body/np.pi*e*(1-.75*glass);half=(W//2,H//2);p2,n2=(cv2.resize(a,half,interpolation=0) for a in (pic.points,pic.normals));vw=rays(hero,*half)
seen=T.mirror(p2,n2,vw,np.where(cv2.resize(glass[...,0],half)>.05,.004,-1).astype('f4'),env,lay['glow'],pl.dist,pl.thick,8,0)
# The surroundings are known only coarsely, so what the panes mirror is shown soft: brightness and colour, no shapes.
gm=(cv2.resize(glass[...,0],half)>.05).astype('f4');gw=cv2.GaussianBlur(gm,(0,0),W/130)[...,None]
seen=cv2.GaussianBlur(np.minimum(seen,np.percentile(seen[gm>0],97) if (gm>0).any() else 1)*gm[...,None],(0,0),W/130)/np.maximum(gw,1e-3);seen=seen.astype('f4')
sl=seen@LUMA;cm=np.stack([cv2.medianBlur(np.minimum(seen[...,i],200).astype('f4'),5) for i in range(3)],-1);seen=np.where((sl>1.5*(cm@LUMA)+.02)[...,None],cm,seen)
fr=np.minimum(2*(.04+.96*(1-np.clip(-(vw*n2).sum(-1),0,1))**5),.9)[...,None];place+=cv2.resize(seen*fr,(W,H))*glass
near=np.isin(pic.kind,GROUND)&(np.linalg.norm(pic.points,axis=-1)<30);key=float(np.median((place@LUMA)[near]));lux=np.percentile((e@LUMA)[near],[5,50,95]);print('ground lux',lux.round(2),'cd/m2',round(key,3))
if lux[1]<1 and not os.environ.get('SHOW'):refuse('the lamps found do not reach the visible ground: only a dark picture would be left')
stops=float(np.clip(np.log2(np.median((emitown@LUMA)[lit>.9])/(2.8*max(key,.05))),0,5)) if shown>400 else 0.
place=place*(1-lit[...,None])+emitown*2**-stops;rad=place*(1-pic.sky[...,None])+lay['sky']*pic.sky[...,None];MB('mirror')
# ---------------------------------------------------------------- the lamps themselves, one shape for all
yy,xx=np.mgrid[0:H,0:W].astype('f4');solid=1-pic.sky[...,None]
for q in lamps:
  if q['cam']!='view':continue
  d=float(np.linalg.norm(q['p']));m=cv2.resize(mask(n0+q['mask']).astype('f4'),(W,H),interpolation=cv2.INTER_AREA);x0,y0,x1,y1=(int(v*W/OW) for v in q['box']);wd=x1-x0;keepm=np.zeros_like(m);keepm[max(y0-2,0):y1+3,max(x0-2,0):x1+3]=1;m*=keepm
  prof=m[y0:y1+1,max(x0-2,0):x1+3].sum(1);top=int(min(len(prof),1.8*wd+2));wide=prof[:top].max() if top else 0
  if wide>=12:
    core=np.nonzero(prof[:top]>.72*wide)[0];r0,r1=y0+core.min(),y0+core.max();band=m[r0:r1+1];cx=(band*xx[r0:r1+1]).sum()/band.sum();cy=(r0+r1)/2;flat=(r1-r0)<.4*wide
    if flat:cy=r0+.7*(r1-r0)
    # the head's tilt, from the middle line of its upper edge
    ax=np.array([wide*.18,max(wide*.09,1.2)]) if not flat else np.array([wide*.33,max((r1-r0)*.25,1.)])
    inner=cv2.GaussianBlur(np.where((yy>=r0)&(yy<=r1),m,0),(0,0),.8)[...,None];tex=np.clip(ltex/max(float(np.median(ltex[m>.5])),1e-4),.5,1.25)[...,None]
    gl=8*np.exp(-(((xx-cx)/(.32*wide))**2+((yy-cy)/(.2*wide))**2))+.7;src=np.exp(-np.maximum(0,((xx-cx)/ax[0])**2+((yy-cy)/ax[1])**2)**3)
    area=np.pi*ax[0]*ax[1]*(d/px(W))**2;rad=np.where(m[...,None]>.02,rad*(1-m[...,None])+m[...,None]*.25*tex*warm,rad)+inner*(gl[...,None]*tex+src[...,None]*q['lm']/(2*np.pi)/area)*warm
  else:
    u,v=project(hero,W,H,q['p'][None]);s=max(.1*px(W)/d,.8);cover=np.exp(-(((xx-u[0])**2+(yy-v[0])**2)/s**2)**1.5);rad+=cover[...,None]*warm*(q['lm']/(2*np.pi)/(np.pi*(s*d/px(W))**2))
rad=np.maximum(rad,0).astype('f4')
normals8=cv2.resize((pic.normals*127+128).astype('u1'),(960,540));kinds8=cv2.resize(pic.kind,(960,540),interpolation=0);y=place@LUMA;solidpx=(pic.sky<.5)&(lit<.05);glass=glass[...,0]>.5
mean=float(np.exp(np.log(np.maximum(y[solidpx],1e-3)).mean()))
for k in ('pic','pl','lay','e','body','place','own','emitown','light','env','sky','solid','D0','y','solidpx','seen','xx','yy','ltex','view','dist','kind','allm','panes','edge','gr','plant','inner','leaf','gm','gw'):globals().pop(k,None)
import gc;gc.collect()
# ---------------------------------------------------------------- developed as a long exposure
sys.argv=['x'];exec(open(S+'code/devn.py').read().split("if __name__")[0].split("S='/tmp")[0]);src=open(S+'code/devn.py').read();exec(src[src.index('def guided'):src.index("if __name__")])
ev=float(np.clip(2.2*(mean/float(os.environ.get('KEY','.75')))**.8,.05,40));print('mean cd/m2',round(mean,3),'exposure',round(ev,2))
a=np.maximum(rad@D.balance(D.blackbody(KELVIN),.36).T.astype('f4'),0)*(.18/ev);a*=np.minimum(1,1500/np.maximum(a@LUMA,1e-6))[...,None];a=np.maximum(D.grain(D.glow(a,.02),4000),0)
cv2.imwrite(F+'night.png',D.finish(tone(a,1.45,(-8.,5.)))[...,::-1]);photo=cv2.resize(cv2.imread(F+'view.png'),(W,H),interpolation=cv2.INTER_AREA);chk=photo.copy();chk[lit>.5]=chk[lit>.5]//2+np.array([0,110,127],'u1');chk[glass]=chk[glass]//2+np.array([110,60,0],'u1')
for q in lamps:
  if q['cam']=='view':b=[int(v*W/OW) for v in q['box']];cv2.rectangle(chk,(b[0],b[1]),(b[2],b[3]),(0,0,255),2);cv2.putText(chk,'%.0f m'%np.linalg.norm(q['p']),(b[0],b[3]+22),0,.8,(0,0,255),2)
pal=(np.random.default_rng(3).random((16,3))*255).astype('u1');cv2.imwrite(F+'check.jpg',np.vstack([np.hstack([cv2.resize(photo,(960,540)),cv2.resize(chk,(960,540))]),np.hstack([pal[kinds8],normals8])]))
json.dump(ABOUT|{'refused':'; '.join(WHY) or None,'lamps':[{k:(np.round(v,2).tolist() if isinstance(v,np.ndarray) else float(v) if isinstance(v,np.floating) else v) for k,v in q.items() if k in('p','how','size','lm','cam','score')} for q in lamps],'lit_share':float(shown/W/H),'stops':stops,'exposure':ev,'mean':mean,'sun':[float(v) for v in sun],'day':float(DAY),'lux':lux.tolist(),'seconds':time.time()-t0,'peak_mb':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024},open(F+'record.json','w'),indent=1);MB('done')
