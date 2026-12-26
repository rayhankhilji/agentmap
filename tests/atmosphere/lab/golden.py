# ruff: noqa
import sys,time,pickle,numpy as np,cv2
from datetime import datetime,timezone
from PIL import Image
import os; S = os.environ['LAB'] + '/'
from agentmap.core import *
from agentmap.atmosphere import relight as R, develop as D
from agentmap.atmosphere.sky import Sky,Air
from agentmap.atmosphere.sun import celestial,direction
from agentmap.atmosphere.detail import *
pic=pickle.load(open(S+'w/pic.pkl','rb'))
when=datetime.fromisoformat(sys.argv[1]);out=sys.argv[2]
c=celestial(LatLon(lat=48.860208,lon=2.341138),when);print('sun',c.sun_azimuth,c.sun_apparent_elevation)
t=time.time();sky=Sky(c.sun_azimuth,c.sun_elevation,Air(aod=.12));env=sky.environment(1024,sun=False).astype('f4');E=np.array(sky.sun_illuminance);print('sky',time.time()-t,'sun lux',E,'dome lux',sky.irradiance(np.array([0,0,1.])))
light=R.Light(env,direction(c.sun_azimuth,c.sun_apparent_elevation),E)
t=time.time();emit=np.zeros_like(pic.place.albedo);L=R.relight(pic,light,emit);print('relight',time.time()-t)
pickle.dump(L,open(S+f'w/{out}.pkl','wb'),protocol=4)
rad=R.compose(pic,L)
y=rad@LUMA;key=np.exp(np.log(np.maximum(y[pic.sky<.5],1e-6)).mean())
a=np.maximum(rad@D.balance(np.array([1,.63,.35]),.15).T.astype('f4'),0)*(.125/key)
Image.fromarray(D.finish(D.tone(D.glow(a,.05),1.45))).save(S+f'w/{out}.png')
P=pic.place;w=np.zeros(pic.kind.shape,bool);w[500:640,1260:1400]=1  # shaded front on the left
only=R.soft_light(pic.points,pic.normals,light.sky,np.zeros_like(L['glow']),P)
f=lambda a:np.round(np.median(a[w],0));print('left front: sky alone',f(only),'with what the street throws back',f(L['soft']),'sun',f(L['hard']))
import resource;print('peak MB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
