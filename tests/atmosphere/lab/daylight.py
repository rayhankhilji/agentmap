# ruff: noqa
"""Is a panorama taken by day under a dull sky? Judged from the sky alone and from shadows on the ground: no network."""
import cv2,numpy as np
def features(bgr):
  im=cv2.resize(bgr,(1024,512),interpolation=cv2.INTER_AREA).astype('f4');b,g,r=im[...,0],im[...,1],im[...,2];y=.21*r+.72*g+.07*b
  el=90-(np.arange(512)+.5)*180/512;gr=cv2.GaussianBlur(np.hypot(cv2.Sobel(y,5,1,0),cv2.Sobel(y,5,0,1)),(0,0),2)
  up=(el>12)[:,None]&(im.max(-1)>4);cand=up&(gr<14)&(b>r*.86)&(b>=g*.93)
  n,lab,st,_=cv2.connectedComponentsWithStats(cand.astype('u1'));sky=np.zeros_like(cand)
  w=np.cos(np.radians(el))[:,None]*np.ones((1,1024))
  for i in range(1,n):
    if st[i,4]>1500 and st[i,1]<230:sky|=lab==i
  W=(w*sky).sum()/(w*up).sum()
  if W<.02:return dict(sky=float(W),blue=1.,light=0.,ground=0.,burn=0.,glare=0.,edge=0.)
  sat=(b-r)/np.maximum(b,1);blue=(w*(sky&(sat>.22))).sum()/(w*sky).sum()
  lin=lambda q:(q/255)**2.2
  G=((el<-10)&(el>-38))[:,None]&(im.max(-1)>8);sl=np.median(lin(y)[sky]);gl=np.median(lin(y)[G])
  # shadows: strong steps in brightness on the ground where the darker side is also the bluer one
  s=cv2.GaussianBlur(im,(0,0),2)+3;ly=np.log2(.21*s[...,2]+.72*s[...,1]+.07*s[...,0])*2.2;lc=np.log2(s[...,0]/s[...,2])*2.2;d=8
  e=0.;N=0
  for ax in (0,1):
    dy=np.roll(ly,-d,ax)-np.roll(ly,d,ax);dc=np.roll(lc,-d,ax)-np.roll(lc,d,ax);step=G&(abs(dy)>1.1);e+=(step&(-np.sign(dy)*dc>.12*abs(dy))).sum();N+=G.sum()
  return dict(sky=float(W),blue=float(blue),light=float(sl),ground=float(gl/max(sl,1e-4)),burn=float((im.min(-1)[sky]>250).mean()),glare=float((lin(y)[sky]>.95).mean()),edge=float(e/N))
