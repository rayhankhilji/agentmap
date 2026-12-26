# ruff: noqa
"""usage: prep.py <folder> <lat> <lon> <id or -> <heading>. Chooses the photo, fetches it and its neighbour on the same ride."""
import json,sys,os,cv2,numpy as np
from datetime import datetime,timedelta,UTC
sys.path.insert(0,sys.path[0])
from choose import choose,near,metres
from agentmap.core import http,LatLon
from agentmap.atmosphere.sun import celestial
def main(d,la,lo,first,head):
  la,lo,head=float(la),float(lo),float(head);os.makedirs(d,exist_ok=True);f,seen=choose(la,lo,None if first=='-' else first)
  json.dump(seen,open(d+'/choice.json','w'),indent=1)
  if f is None:
    why=seen[0]['refused'] if seen else 'no panorama here'
    json.dump({'refused':f'no photo taken by day under a dull sky within 100 m, {len(seen)} looked at; the nearest: {why}','choice':seen},open(d+'/record.json','w'),indent=1);print('REFUSED',why);sys.exit(3)
  p=f['properties'];x,y=f['geometry']['coordinates'];t=datetime.fromisoformat(p['datetime']).astimezone(UTC)
  open(d+'/pano.jpg','wb').write(http.get(f['assets']['hd']['href']))
  # A second look at every lamp: the panorama of the same ride about 8 m away.
  N=[g for g in near(y,x,25) if 4<=metres(g,y,x)];N.sort(key=lambda g:(g['collection']!=f['collection'],abs(metres(g,y,x)-8)));n=[]
  for g in N:   # one before and one behind: a lamp cannot be overhead in both
    u,v=g['geometry']['coordinates'];q=dict(id=g['id'],east=(u-x)*111320*np.cos(np.radians(y)),north=(v-y)*111320,heading=float(g['properties'].get('view:azimuth') or 0))
    if len(n)==2 or (n and n[0]['east']*q['east']+n[0]['north']*q['north']>0):continue
    open(d+f'/near{len(n)}.jpg','wb').write(http.get(g['assets']['hd']['href']));n.append(q)
  w=t.replace(hour=11,minute=0,second=0)-timedelta(hours=x/15)
  while celestial(LatLon(lat=y,lon=x),w).sun_elevation>-14 and w<t+timedelta(days=2):w+=timedelta(minutes=5)
  json.dump(dict(lat=y,lon=x,taken=t.isoformat(),when=w.isoformat(),id=f['id'],pano_heading=float(p.get('view:azimuth') or 0),heading=head,licence=p.get('license'),by=[q.get('name') for q in f.get('providers',[])],metres_from_place=seen[-1]['metres'],asked=None if first=='-' else first,looked_at=len(seen),neighbours=n,light=seen[-1]['light']),open(d+'/view.json','w'),indent=1,ensure_ascii=False)
  print(d.split('/')[-1],f['id'][:8],'%.0f m away'%seen[-1]['metres'],'looked at',len(seen),'neighbours',[round(float(np.hypot(q['east'],q['north'])),1) for q in n],{k:v for k,v in p.items() if 'pitch' in k or 'roll' in k})
if __name__=='__main__':main(*sys.argv[1:])
