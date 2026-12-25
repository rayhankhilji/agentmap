# ruff: noqa
import pickle,numpy as np,cv2
from PIL import Image
from agentmap.atmosphere import night as N
from agentmap.atmosphere.detail import *
import os; S = os.environ['LAB'] + '/'
pic=pickle.load(open(S+'w/pic.pkl','rb'))
e=N.burning(pic,30000.);print([(round(float(b.lumens)),b.position.astype(float).round(1).tolist(),b.colour.astype(float).round(2).tolist()) for b in N.bulbs(pic,e)][:30])
a=to_srgb(e/3000)*255+to_srgb(pic.photo)*60
Image.fromarray(np.clip(a,0,255).astype('u1')).resize((1920,1080),3).save(S+'w/burn.jpg')
