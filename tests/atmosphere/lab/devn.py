# ruff: noqa
import sys,numpy as np,cv2
from PIL import Image
from agentmap.atmosphere import develop as D
from agentmap.atmosphere.detail import *
MIX=.8;SHORT=4.0
import os; S = os.environ['LAB'] + '/'
def hold(a,above=.3,keep=.2):
  """Hold back bright areas as a phone or a careful print does: large areas only, detail inside them stays."""
  y=np.log2(np.maximum(a@LUMA,1e-5)/.18);h,w=y.shape;s=cv2.resize(np.clip(y,-8,6.5),(w//4,h//4),interpolation=cv2.INTER_AREA)
  b=cv2.resize(cv2.ximgproc.guidedFilter(s,s,40,.6),(w,h)) if hasattr(cv2,'ximgproc') else guided(s,40,.6,w,h)
  return a*(2**(-(1-keep)*np.maximum(b-above,0)))[...,None]
def short(a,stops=None):
  """The lit shop from a shorter exposure, as a photographer brackets a night street."""
  m=cv2.resize(cv2.imread(S+'lil/lit.png',0),a.shape[1::-1],interpolation=cv2.INTER_AREA).astype('f4')/255
  return a*(1-m*(1-2.**-(SHORT if stops is None else stops)))[...,None]
def guided(s,r,e,w,h):
  m=lambda x:cv2.blur(x,(2*r+1,2*r+1));u=m(s);v=m(s*s)-u*u;k=v/(v+e);c=u-k*u
  return cv2.resize(m(k),(w,h))*cv2.resize(s,(w,h))+cv2.resize(m(c),(w,h))
def tone(a,con,stops):
  """Half of the curve per channel (light burns out to white), half on brightness (colour stays)."""
  y=np.maximum(a@LUMA,1e-7);p=to_linear((D.tone(a,con,stops)*255)/255.) if False else None
  c=D.tone(a,con,stops);g=D.tone(np.repeat(y[...,None],3,-1),con,stops)[...,:1]
  lin=lambda x:np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
  q=lin(g)*a/y[...,None];over=q.max(-1,keepdims=True);gg=lin(g);k=np.where(over>1,(1-gg)/np.maximum(over-gg,1e-6),1);q=gg+(q-gg)*np.clip(k,0,1)
  return to_srgb(np.clip(MIX*lin(c)+(1-MIX)*q,0,1).astype('f4'))
if __name__=='__main__':
  n,ev,wb,con=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4])
  rad=np.load(S+f'w/{n}.npy').astype('f4')
  a=np.maximum(rad@D.balance(D.blackbody(2700),wb).T.astype('f4'),0)*(.18/ev)
  top=a@LUMA;a*=np.minimum(1,1500/np.maximum(top,1e-6))[...,None];a=D.glow(a,.02);a=np.maximum(D.grain(a,4000),0)
  o=D.finish(tone(a,con,(-8.,5.)));Image.fromarray(o).save(S+f'w/{n}.png');Image.fromarray(o).resize((1600,900),3).save(S+f'w/{n}_s.jpg',quality=90)
