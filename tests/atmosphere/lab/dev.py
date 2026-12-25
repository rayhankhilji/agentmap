# ruff: noqa
import pickle,sys,numpy as np
from PIL import Image
from agentmap.atmosphere import develop as D, relight as R
from agentmap.atmosphere.detail import *
import os; S = os.environ['LAB'] + '/'
pic=pickle.load(open(S+'w/pic.pkl','rb'));L=pickle.load(open(S+f'w/{sys.argv[1]}.pkl','rb'))
rad=R.compose(pic,{a:b[::2,::2] if a in('place','sky') else b for a,b in L.items()}) if 0 else shrink(R.compose(pic,L),1920,1080)
y=rad@LUMA;body=shrink(pic.sky,1920,1080)<.5
key=np.exp(np.log(np.maximum(y[body],1e-6)).mean())
o=[]
for ev,wb,con in [(0,.25,1.3),(0,.25,1.6),(.3,.1,1.45),(-.4,.4,1.6)]:
  M=D.balance(np.array([1.0,.63,.35]) if 'g' in sys.argv[1] else np.ones(3),wb)
  a=np.maximum(rad@M.T.astype('f4'),0)*(.12*2**ev/key);o.append(D.finish(D.tone(D.glow(a,.05),con)))
Image.fromarray(np.vstack([np.hstack(o[:2]),np.hstack(o[2:])])).resize((1920,1080),3).save(S+'w/dev.jpg',quality=92)
