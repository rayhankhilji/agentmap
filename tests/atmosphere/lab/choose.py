# ruff: noqa
"""For a place and a direction: the nearest panorama taken by day under a dull sky, from any ride. Or the reason why not."""
import json,sys,cv2,numpy as np
sys.path.insert(0,sys.path[0])
from daylight import features
from agentmap.core import http
SEARCH='https://api.panoramax.xyz/api/search';REACH=100
def why_not(f):
  if f['sky']<.08:return 'hardly any sky to be seen, so the light cannot be judged'
  if f['light']<.12:return 'the photo was taken in the dark'
  if f['ground']>2:return 'the sky is darker than the ground: taken at night or edited'
  if f['blue']>.40:return 'the sun shines: %d %% of the sky is blue'%round(100*f['blue'])
def usable(f):
  p=f['properties'];o=p.get('pers:interior_orientation') or {}
  return o.get('field_of_view')==360 and (o.get('sensor_array_dimensions') or [0])[0]>=5000 and 'nd' not in str(p.get('license','')).lower().split('-')
def metres(f,la,lo):
  x,y=f['geometry']['coordinates'];return np.hypot((x-lo)*111320*np.cos(np.radians(la)),(y-la)*111320)
def near(la,lo,reach):
  dy=reach/111320;dx=dy/np.cos(np.radians(la));F=http.get_json(SEARCH,{'bbox':f'{lo-dx:.6f},{la-dy:.6f},{lo+dx:.6f},{la+dy:.6f}','limit':500})['features']
  return sorted((f for f in F if usable(f) and metres(f,la,lo)<=reach),key=lambda f:(metres(f,la,lo),f['id']))
def choose(la,lo,first=None,most=14):
  """`first`: id of the panorama asked for. Returns the one to use or None, and what was looked at."""
  F=near(la,lo,REACH);F.sort(key=lambda f:f['id']!=first);seen=[];rides={}
  for f in F:
    n=rides.get(f['collection'],0)
    # Light changes little along one ride: one look, a second one only if the first could not tell.
    if n>=1:continue
    rides[f['collection']]=n+1
    q=features(cv2.imdecode(np.frombuffer(http.get(f['assets']['sd']['href']),'u1'),1));w=why_not(q)
    if q['sky']<.08:rides[f['collection']]=0 if sum(s['collection']==f['collection'] for s in seen)<2 else 1
    seen.append(dict(id=f['id'],collection=f['collection'],metres=round(float(metres(f,la,lo)),1),taken=f['properties']['datetime'],refused=w,light={k:round(v,3) for k,v in q.items()}))
    if w is None:return f,seen
    if len(seen)>=most:break
  return None,seen
if __name__=='__main__':
  f,s=choose(float(sys.argv[1]),float(sys.argv[2]),sys.argv[3] if len(sys.argv)>3 else None);print(f and f['id'],json.dumps(s,indent=0))
