# ruff: noqa
"""usage: lille_final.py <name> <out> <ev> <wb> <contrast> : develops, writes picture and record"""
import sys,json,cv2,numpy as np
from PIL import Image
from devn import *
import devn
n,out=sys.argv[1:3];ev,wb,con=map(float,sys.argv[3:6]);wet='wet' in out
rad=np.load(S+f'w/{n}.npy').astype('f4');a=np.maximum(rad@D.balance(D.blackbody(2700),wb).T.astype('f4'),0)*(.18/ev);top=a@LUMA;a*=np.minimum(1,1500/np.maximum(top,1e-6))[...,None]
o=Image.fromarray(D.finish(tone(np.maximum(D.grain(D.glow(a,.02),4000),0),con,(-8.,5.))))
rec={"altered":True,"is_an_observation":False,"digital_source_type":"http://cv.iptc.org/newscodes/digitalsourcetype/algorithmicallyEnhanced","made_by":"agentmap.atmosphere, calculation only, no image generator",
"shows":"Rue Esquermoise, Lille, as it might look on 23 September 2026 at 21:30 local time"+(", wet after rain" if wet else ""),
"source":{"id":"panoramax:c0dffa85-8d8b-4928-80ff-38c24a5a059d","credit":"métropole européenne de Lille","licence":"etalab-2.0","view":{"heading":146,"pitch":10,"hfov":98,"width":2560,"height":1440},"recorded_time":"2026-09-23T04:33:01Z","note":"the recorded clock runs two hours early: at that time the sun was 10.6 degrees below the horizon; the light fits 06:33Z"},
"calculated":["sun 17.3 degrees below the horizon, moon 20 degrees up at azimuth 149 and 91 % lit: hidden behind the houses in this view","night sky from the atmosphere model","light of the lanterns with shadows and two bounces between the fronts","positions of three lanterns, from two or three panoramas each; the nearest lies within 11 cm of all three lines of sight","brightness of the shop windows, 45 cd/m2 in the middle, from the photo and the daylight the sky model gives for the moment it was taken","light the shop throws on the pavement","reflections in dark panes"]+(["darkening of wet stone, water film and puddles, mirror images traced through the place"] if wet else []),
"assumed":["all lanterns are on, 3500 lumens each, 2700 kelvin, light downwards only: no register lists them","two more lanterns behind the camera at the same height","the shop is lit as it was in the photo, though it would be closed","every other window is dark: the photo shows no light in them","people, bicycles and cars stand where they stood in the morning; the cyclist has no lamp","glow of the city sky 0.008 cd/m2 at the zenith","camera height 2.1 m, from fixed points seen in neighbouring panoramas"]+(["how much water lies where: no rain was measured, puddle places follow a random relief and the darkness of the stone"] if wet else []),
"by_hand":["outline of the four lit panes","outline of the lamp compartment in the nearest lantern"],
"development":"the shop is shown four stops darker than the street, as when a photographer blends two exposures"}
T='tests/atmosphere/lab/'
x=Image.Exif();x[0x010E]=("ALTERED, not an observation. "+rec["shows"]+". Calculated by agentmap.atmosphere from a Panoramax picture. Credit: metropole europeenne de Lille, etalab-2.0.")
xmp=('<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:Iptc4xmpExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/" Iptc4xmpExt:DigitalSourceType="'+rec["digital_source_type"]+'"/></rdf:RDF></x:xmpmeta>').encode()
o.save(T+out+'.jpg',quality=88,exif=x,xmp=xmp);json.dump(rec,open(T+out+'.json','w'),indent=1,ensure_ascii=False)
o.save(S+f'w/{n}.png');o.resize((1600,900),3).save(S+f'w/{n}_s.jpg',quality=90)
