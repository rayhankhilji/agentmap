# ruff: noqa
"""How two panoramas of one ride stand to each other: turn and direction of travel from matching points in the pictures.
The recorded positions only give the length of the way between them."""
import cv2,json,numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Ro
from agentmap.core import Camera
from agentmap.atmosphere.rays import rays,sample
def points(files,cams):
  s=cv2.SIFT_create(1500,contrastThreshold=.02);V,D=[],[]
  for f,c in zip(files,cams):
    im=cv2.imread(f,0);k,d=s.detectAndCompute(im,None)
    if d is None:continue
    p=np.array([q.pt for q in k],'f4');r=rays(c,im.shape[1],im.shape[0]);v=r[np.clip(p[:,1].round().astype(int),0,im.shape[0]-1),np.clip(p[:,0].round().astype(int),0,im.shape[1]-1)]
    V.append(v);D.append(np.sqrt(d/(d.sum(1,keepdims=True)+1e-6)))
  return np.concatenate(V),np.concatenate(D).astype('f4')
def align(F,cams,near,first=0):
  """Returns turn (3x3: near rays into the frame of the first), way (metres) and how many points agree; None if too few."""
  a,da=points([F+f'r{i}.png' for i in range(8)],[cams[f'r{i}'] for i in range(8)]);b,db=points([F+f'n{first+i}.png' for i in range(10)],[Camera(heading=(near['heading']+36*i)%360,pitch=20,hfov=50) for i in range(10)])
  m=cv2.BFMatcher(cv2.NORM_L2).knnMatch(db,da,k=2);best={}
  for p,q in m:
    if p.distance<.82*q.distance and (p.trainIdx not in best or best[p.trainIdx].distance>p.distance):best[p.trainIdx]=p
  A=np.array([a[q.trainIdx] for q in best.values()]);B=np.array([b[q.queryIdx] for q in best.values()])
  t0=np.array([near['east'],near['north'],0.]);L=np.linalg.norm(t0);az0=np.arctan2(t0[1],t0[0])
  def parts(x):return Ro.from_rotvec(x[:3]).as_matrix(),np.array([np.cos(x[3])*np.cos(x[4]),np.sin(x[3])*np.cos(x[4]),np.sin(x[4])])
  def off(x):
    R,t=parts(x);n=np.cross(t,B@R.T);return np.degrees((A*n).sum(1)/np.maximum(np.linalg.norm(n,axis=1),.05))
  # Far away things hardly move: keep only pairs that a turn of up to 20 degrees and this way can explain.
  best=None
  for yaw in np.radians(np.arange(-16,17,4)):
    for f in (3.,):
      x=np.array([0,0,yaw,az0,0.]);w=(A*(B@parts(x)[0].T)).sum(1)>np.cos(np.radians(75))
      if w.sum()<40:continue
      for scale in (3.,1.,.3):x=least_squares(lambda q:off(q)[w],x,loss='cauchy',f_scale=scale).x
      n=(abs(off(x))<.5).sum()
      if best is None or n>best[0]:best=(int(n),x)
  if best is None:return None
  n,x=best;R,t=parts(x);turn=np.degrees(np.linalg.norm(x[:3]));bend=np.degrees(np.arccos(np.clip(t@t0/L,-1,1)))
  print('panoramas: %d of %d points agree, turned %.1f degrees (tilt %.1f), way %.0f degrees off the record'%(n,len(A),turn,np.degrees(np.hypot(x[0],x[1])),bend))
  # The equations hold forwards and backwards alike: seen points must lie in front of both cameras.
  v=B@R.T;c=(A*v).sum(1);good=(abs(off(x))<.5)&(c<np.cos(np.radians(1.5)));front=((A@t-c*(v@t))/(1-c*c)>0)&((c*(A@t)-v@t)/(1-c*c)>0);share=float(front[good].mean()) if good.any() else 0
  print('   in front of both: %.0f %% of %d'%(100*share,good.sum()))
  if share<.1 and good.sum()>=30:   # the whole ride has its headings recorded back to front
    print('   recorded heading is turned round by 180 degrees');t=-t
  elif share<.75:return None
  if n<40 or n<.25*len(A) or turn>25 or bend>45:return None
  return R,t*L,n,bool(share<.1)
