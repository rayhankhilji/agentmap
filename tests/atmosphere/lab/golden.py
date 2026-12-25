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
def show(rad,ev=0,wb=.5,name=out):
  y=rad@LUMA;body=pic.sky<.5
  key=np.exp(np.log(np.maximum(y[body],1e-6)).mean());print('key cd/m2',key)
  white=E+sky.irradiance(np.array([0,0,1.]));M=D.balance(white,wb)
  a=np.maximum((rad@M.T.astype('f4')),0)*(.13*2**ev/key)
  a=D.tone(D.glow(a,.05));Image.fromarray(D.finish(a)).save(S+f'w/{name}.png');Image.fromarray(D.finish(a)).resize((1920,1080),3).save(S+f'w/{name}_s.jpg',quality=93)
show(rad)
