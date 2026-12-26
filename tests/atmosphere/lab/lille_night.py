# ruff: noqa
"""Rue Esquermoise, Lille, at night. usage: lille_night.py <iso time> <name>"""
import sys,time,json,pickle,cv2,numpy as np,resource
from datetime import datetime
from PIL import Image
import os; S = os.environ['LAB'] + '/'
from agentmap.core import LatLon,Camera
from agentmap.atmosphere import relight as R,develop as D,trace as T,wet as WET
from agentmap.atmosphere.place import Kind,NORTH
from agentmap.atmosphere.sky import Sky,Air,Moon
from agentmap.atmosphere.sun import celestial
from agentmap.atmosphere.rays import *
from agentmap.atmosphere.detail import *
t0=time.time()
pic=pickle.load(open(S+'w/lil.pkl','rb'));pl=pic.place;W,H=pic.size
when=datetime.fromisoformat(sys.argv[1]);out=sys.argv[2]
c=celestial(LatLon(lat=50.6382144,lon=3.0609116),when)
DAY=7800.        # lux on open ground when the photo was taken: own sky, sun at 8 degrees, half cloudy
LUMENS,KELVIN=3500.,2700.   # assumed
sky=Sky(c.sun_azimuth,c.sun_elevation,Air(light_pollution=.008,cloud_cover=0),moon=Moon(azimuth=c.moon_azimuth,elevation=c.moon_elevation,phase_angle=float(np.degrees(np.arccos(2*c.moon_illuminated_fraction-1))),distance_km=c.moon_distance_km))
env=sky.environment(1024,sun=False).astype('f4')
warm=D.blackbody(KELVIN).astype('f4')
tri=json.load(open(S+'lil/lamps.json'))
# Direction from this picture, distance from the neighbouring panoramas.
VIEW=rays(pic.camera,W,H);tri['A']=(VIEW[130,962]*np.linalg.norm(tri['A'])).tolist()
from agentmap.atmosphere.place import DEPTH_OF,GROUND
DEPTH_OF=dict(DEPTH_OF);DEPTH_OF[Kind.THIN]=.3
pl.thick=np.array([DEPTH_OF[Kind(i)] for i in range(len(Kind))],'f4')[pl.kind]
hh,ww=pl.dist.shape;a0=VIEW[130,962];row=int((.5-np.arcsin(a0[2])/np.pi)*hh);col=int((np.arctan2(a0[0],a0[1])/2/np.pi+.5)*ww)
lantern=np.zeros((hh,ww),bool);lantern[row-70:row+70,col-90:col+90]=pl.dist[row-70:row+70,col-90:col+90]<100
ltex=cv2.GaussianBlur(pic.own@LUMA,(0,0),1.)
MB=lambda n:print(n,'peak MB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
MB('loaded')
pl.thick[lantern]=0;pl.blocks=np.where(np.isin(pl.kind,GROUND),0,pl.thick).astype('f4')
spots=[np.array(tri[n],'f4') for n in 'ABC']+[np.array([-15.3,7.7,3.9],'f4'),np.array([-45,24.3,3.9],'f4')]
lamps=[R.Lamp(p,LUMENS,warm,cutoff=88.,radius=.1) for p in spots]
# Shop windows that are already lit: mask from lit.png (picture), and the same radiance on the coarse panorama.
panes=[[(1787,809),(1990,795),(2016,1112),(1802,1077)],[(2052,797),(2325,766),(2331,692),(2364,690),(2376,782),(2392,810),(2460,1395),(2120,1292),(2095,1290),(2077,1110)],[(1364,845),(1441,839),(1441,1013),(1364,1000)],[(1450,838),(1482,836),(1484,805),(1512,783),(1538,779),(1543,1027),(1450,1013)]]
big=np.zeros((H*2,W*2),'u1')
for q in panes:cv2.fillPoly(big,[np.array(q)*2],255)
lit=cv2.GaussianBlur(cv2.resize(big,(W,H),interpolation=cv2.INTER_AREA),(0,0),.7).astype('f4')/255
own=pic.own/pl.exposure*DAY
# The panes also mirror the grey morning: take out what is not of the lamps' colour.
grey=np.clip((own[...,2]-own[...,0]/7)/(1-1/7),0,None)
grey=cv2.GaussianBlur(np.minimum(grey,own.min(-1))*lit,(0,0),14)/np.maximum(cv2.GaussianBlur(lit,(0,0),14),1e-3)
own=np.maximum(own-.9*(lit*grey)[...,None]*np.array([.95,1,1.05],'f4'),.12*own)
cv2.imwrite(S+'lil/lit.png',(lit*255).astype('u1'))
# Colour noise of the dark corners would be lifted with them: brightness stays sharp, colour is calmed.
y=np.maximum(own@LUMA,1e-4)[...,None];c0=own*lit[...,None];w0=cv2.GaussianBlur((y[...,0]*lit),(0,0),3.5)[...,None]
own=np.where(lit[...,None]>.01,y*cv2.GaussianBlur(c0,(0,0),3.5)/np.maximum(w0,1e-3),own)
own_emit=own*lit[...,None]
SHORT=2.**-4   # the shop is shown from an exposure four stops shorter, as a photographer brackets a night street
gh,gw=pl.albedo.shape[:2];v=rays(NORTH,gw,gh);x,y=project(pic.camera,W,H,v);ins=(x>0)&(x<W-1)&(y>0)&(y<H-1)
k=(W/ (2*np.tan(np.radians(pic.camera.hfov/2))))*2*np.pi/gw
emit=np.where(ins[...,None],sample(cv2.GaussianBlur(own_emit,(0,0),k/2),np.where(ins,x,0),np.where(ins,y,0)),0).astype('f4')
print('shop cd/m2 median',np.median((own@LUMA)[lit>.9]),'95%',np.percentile((own@LUMA)[lit>.9],95))
light=R.Light(env,lamps=lamps)
light.sky=env
# Thin dark things before the bright sky keep a coloured seam from the lens: grey and dark there.
edge=cv2.dilate((pic.sky>.03).astype('u1'),np.ones((5,5)))*(pic.sky<.97)*(pic.kind!=Kind.BUILDING)
g=np.minimum(pic.own@LUMA,.05*pl.exposure/np.pi*np.maximum(pic.before.mean(-1),.1))[...,None]*np.array([1,.97,.92],'f4')
pic.own=np.where((edge>0)[...,None],g,pic.own).astype('f4')
MB('before relight');pic.photo=pic.own
lay=R.relight(pic,light,emit);MB('relit')
lay['albedo']=np.minimum(lay['albedo'],.8)
body=lay.pop('albedo');e=lay['hard']+lay['soft'];del lay['place'],lay['hard'],lay['soft'],own;pic.own=pic.before=None
D0=np.log(np.clip(np.linalg.norm(pic.points,axis=-1),.5,1e3)).astype('f4');jump=cv2.dilate(D0,np.ones((3,3)))-cv2.erode(D0,np.ones((3,3)))>.12
jump=cv2.dilate(jump.astype('u1'),np.ones((5,5)))>0
yb=body@LUMA;mid=cv2.medianBlur((np.clip(yb,0,1)*255).astype('u1'),15).astype('f4')/255
ye=e@LUMA;me=cv2.medianBlur((np.clip(ye/80,0,1)*255).astype('u1'),31).astype('f4')/255*80
e*=np.where(jump,np.minimum(1,1.1*me/np.maximum(ye,1e-3)),1)[...,None]
body*=np.where(jump,np.minimum(1,1.15*mid/np.maximum(yb,1e-3)),1)[...,None]
del D0,jump,ye,me,yb,mid
ground=np.isin(pic.kind,(Kind.ROAD,Kind.PAVING))
print('ground lux median',np.median((e@LUMA)[ground]),'range',np.percentile((e@LUMA)[ground],[5,95]))
# Dark windows: what the photo shows there is mostly daylight mirrored in the pane. At night the pane mirrors the street.
z=np.load(S+'lil/panes.npz');m=z['masks'];glass=pic.kind==Kind.GLASS
for q in m:
  q=np.unpackbits(q,axis=-1)[...,:W].astype(bool)
  c=np.median(body[q],0) if q.any() else np.ones(3)
  if q.any() and (lit[q]>.5).mean()<.05 and c[0]<1.12*c[2] and (pic.kind[q]==Kind.CLOTH).mean()<.2:glass|=q
del m
glass=cv2.morphologyEx(cv2.medianBlur(glass.astype('u1'),9),cv2.MORPH_CLOSE,np.ones((15,9)));glass=glass*(1-lit);glass=cv2.GaussianBlur(glass.astype('f4'),(0,0),1.2)[...,None]
place=body/np.pi*e*(1-.75*glass)
half=(W//2,H//2);p2,n2=(cv2.resize(a,half,interpolation=0) for a in (pic.points,pic.normals));vw=rays(pic.camera,*half)
rough=np.where(cv2.resize(glass[...,0],half)>.05,.02,-1).astype('f4')
seen=T.mirror(p2,n2,vw,rough,env,lay['glow'],pl.dist,pl.thick,8,0)
cos=np.clip(-(vw*n2).sum(-1),0,1);fr=2*(.04+.96*(1-cos)**5);fr=np.minimum(fr,.9)[...,None]
place+=cv2.resize(seen*fr,(W,H),interpolation=cv2.INTER_LINEAR)*glass
place=place*(1-lit[...,None])+own_emit*SHORT
rad=place*(1-pic.sky[...,None])+lay['sky']*pic.sky[...,None]
dry=rad.copy()
# The light source inside each lantern: a disc of 20 cm under the hood, seen through the clear panes.
view=VIEW
def quad(q):
  b=np.zeros((H*4//4,W),'u1');cv2.fillPoly(b,[np.array(q,'i4')*16],255,cv2.LINE_AA,4);return b.astype('f4')[...,None]/255
# The nearest lantern: a small bright source in the reflector, whose inside darkens towards its corners and keeps the
# photo's own texture, a dark roof, and clear panes that scatter a little light.
yy,xx=np.mgrid[0:H,0:W].astype('f4');ca,sa=np.cos(np.radians(14)),np.sin(np.radians(14));dx,dy=xx-962,yy-129
aa,bb=(dx*ca+dy*sa),(-dx*sa+dy*ca);solid=1-pic.sky[...,None]
inner=quad([(927,96),(1003,117),(992,157),(918,137)]);tex=np.clip(ltex/max(float(np.median(ltex[110:145,930:985])),1e-4),.4,2.)[...,None]
gl=8*np.exp(-((aa/27)**2+(bb/15)**2))+.7
source=np.exp(-np.maximum(0,(aa/15)**2+(bb/7.5)**2)**3)
rad+=solid*inner*(gl[...,None]*tex+source[...,None]*(LUMENS/np.pi/.04))*warm
roof=quad([(938,58),(980,58),(1012,110),(1000,120),(908,95),(915,84)])*(1-inner);rad=np.where(roof>.5,rad*pic.sky[...,None]+solid*.22*tex*warm,rad)
pane=quad([(918,137),(992,157),(980,180),(966,200),(932,194)]);rad+=pane*(1.5*np.exp(-np.maximum(yy-140,0)/28))[...,None]*warm
for i,p in enumerate(spots[:3]):
  if i==0:continue
  q=p+np.array([0,0,.06],'f4');d=np.linalg.norm(q);u=q/d;side=np.cross(u,[0,0,1.]);side/=np.linalg.norm(side);up=np.cross(side,u)
  a=(view@side)*d;b=(view@up)*d;f=view@u>0
  px=d/(W/(2*np.tan(np.radians(pic.camera.hfov/2))))
  tall=max(.1*abs(u[2]),.035);r=np.sqrt((a/.1)**2+(b/tall)**2)
  cover=np.clip((1-r)*min(.1,tall)/px+.5,0,1)*f*min(1,(.1/px)*(tall/px))
  free=pic.sky if i==0 else 1.
  rad+=(cover*free)[...,None]*warm*(LUMENS/(1.8*np.pi)/(np.pi*.1*max(tall,.04)))
# The iron cage hangs in the lamp's full light; its shape is the clean outline against the morning sky.
box=np.zeros((H,W),bool);box[138:216,905:1010]=1;box&=quad([(927,96),(1003,117),(992,157),(918,137)])[...,0]<.5
fall=np.clip(1-(np.arange(H)-150)/110,.35,1)[:,None,None]
rad=np.where(box[...,None],lay['sky']*pic.sky[...,None]+(1-pic.sky[...,None])*warm*.9*fall,rad).astype('f4')
MB('mirror');print('radiance',time.time()-t0)
np.save(S+f'w/{out}.npy',rad.astype('f2') if rad.max()<6e4 else np.minimum(rad,6e4).astype('f2'))
pickle.dump({'glow':lay['glow'],'light':e.astype('f2'),'albedo':body.astype('f2'),'env':env,'emit':emit,'glass':glass.astype('f2'),'short':(own_emit*SHORT).astype('f2'),'lights':(rad-dry).astype('f4')},open(S+f'w/{out}.lay','wb'),protocol=4)
print('peak MB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024,time.time()-t0)
