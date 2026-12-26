# Experiments behind the first relit street

Rough scripts, kept so the result can be repeated; they become `agentmap.atmosphere` functions next. They need a
folder in `LAB` with `hd/<id>.jpg` (the panorama), `hf/` (model weights) and `w/`. In order: `pano.py` (depth and
materials per view), `win.py` (windows, replaced by `panes.py`), `build.py`, `golden.py`, `dev.py`.
`nets.py`, `pano.py` and `win.py` need torch, transformers and depth-anything-3 (installed without its dependencies).

`paris_golden_hour.jpg`: above, the photo as taken; below, **altered by algorithm**: the same view with the light of
8 May 2025, 20:20 local time, under a clear sky. Source: Panoramax picture `ee0f0c46-7667-4b01-a95c-897a62a4b6c0`,
"Immergis pour la Ville de Paris", Licence Ouverte / Open Licence 2.0 (etalab-2.0).

`lille_photo.jpg` is a view cut from the panorama, as taken; `lille_night.jpg` is **altered by algorithm**: the same view
at night. `lille_night.json` says what was calculated, what was assumed and what was done by hand. Source: Panoramax
picture `c0dffa85-8d8b-4928-80ff-38c24a5a059d`, métropole européenne de Lille, etalab-2.0; faces blurred by the source.
In order: `pano.py`, `tri.py` (lanterns from neighbouring panoramas), `panes.py`, `lille_build.py`, `lille_night.py`,
`lille_final.py` (`devn.py` holds the development). Shop panes and the nearest lantern were outlined by hand.
`lille_wet_night.jpg` is **altered by algorithm** too: the same night on wet ground (`lille_wet.py` after `lille_night.py`),
with its record in `lille_wet_night.json`. Same source and licence.

`prep.py`, `look.py` and `dark.py` turn a street view of a panorama into a night view with nothing outlined by hand.
`prep.py` takes the nearest panorama shot by day under a dull sky within 100 m (`choose.py`, `daylight.py`: judged from
the sky, no network) and its neighbours before and behind. `look.py cut`, `depth`, `kinds`, `find`, `outline` run one
after another, each in its own process. In `dark.py` a lamp counts only if its lines of sight from two panoramas meet
and its size agrees (`align.py` finds how the panoramas stand to each other). Networks (depth, materials, panes and
lamps, outlines) judge what is there; none of them makes a pixel. Developed on views in small towns, Lille and Paris.
`draw.py`: rules and seed of the first test; `draw_six.py`: rules, seed and pass mark of the second. Both were written
and pushed, with the method, before the draw. `first/` holds `look.py` and `dark.py` as they were in the first test.

`three_random.jpg`: the test on three random views, photograph left, result right, **altered by algorithm**; none passed.
Record in `three_random.json`. Photographs: Panoramax, CC BY-SA 4.0 (Hamburg by mbuege, Zurich by OneOSMUser) and
etalab-2.0 (Marseille, ville de marseille); this sheet is CC BY-SA 4.0. `automatic.jpg` shows two development views, Paris
and Lille, made the same way (Panoramax, etalab-2.0; pictures ee0f0c46-7667-4b01-a95c-897a62a4b6c0 and
c0dffa85-8d8b-4928-80ff-38c24a5a059d).

`six_random.jpg`: the six drawn views as taken; the method refused all six, three of them wrongly, so no night picture
exists. Reasons and verdicts in `six_random.json`. Photographs: Panoramax, CC BY-SA 4.0 (Utrecht by AlvarJL, Ghent and
Liege by Mizuna, Turin by Hindediou, Rome by NechiforCristian) and etalab-2.0 (Montpellier, montpellier méditerranée
métropole); the sheet is CC BY-SA 4.0.
`development.jpg`: photograph left, right **altered by algorithm**. Views the method was improved on, so no test; made
before its last changes (see `development.json`). Photographs: Panoramax, CC BY-SA 4.0 (Tarbes by luppano, Quimper by
geo-visit, Leuven by Mizuna) and etalab-2.0 (Laval, territoire d'energie mayenne); the sheet is CC BY-SA 4.0.
