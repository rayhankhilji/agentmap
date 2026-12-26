# ruff: noqa
import numpy as np,json
from agentmap.core import Camera
from agentmap.atmosphere.rays import rays
import os; S = os.environ['LAB'] + '/'
O=(50.6382144,3.0609116)
def eye(k):
    p=json.load(open(S+f'hd/{k}.json'))['camera']['position'];return np.array([(p['lon']-O[1])*111320*np.cos(np.radians(O[0])),(p['lat']-O[0])*111320,0])
V={'A':[('5370fdbb',125,20,50,428,437),('b41580ee',125,25,50,440,467),('c0dffa85',128,45,40,480,503)],
'B':[('c0dffa85',125,12,40,406,358),('5fceccd1',122,12,40,147,252)],
'C':[('c0dffa85',125,12,40,400,463),('5fceccd1',122,12,40,320,425)],
'D':[('c0dffa85',303,14,40,335,303),('0a993858',303,30,60,515,232)]}
out={}
for n,v in V.items():
    A=0;b=0;R=[]
    for k,h,p,f,x,y in v:
        d=rays(Camera(heading=h,pitch=p,hfov=f),960,540)[y,x].astype(float);e=eye(k);M=np.eye(3)-np.outer(d,d);A=A+M;b=b+M@e;R.append((e,d))
    q=np.linalg.solve(A,b);out[n]=q.round(2).tolist()
    print(n,q.round(2),'misses m',[round(float(np.linalg.norm(np.cross(q-e,d))),2) for e,d in R],'dist',round(float(np.hypot(*q[:2])),1))
json.dump(out,open(S+'lil/lamps.json','w'))
