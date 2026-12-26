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

`look.py` and `dark.py` turn any street view of a panorama into a night view with nothing outlined by hand: `look.py cut`,
`depth`, `kinds`, `find`, `outline`, each in its own process (1.4 to 1.65 GB), then `dark.py`. Networks (depth, materials,
panes and lamps, outlines) judge what is there; none of them makes a pixel. Developed on views in Lille and Paris only.
`draw.py` holds the rules and the seed of the test on three random views, written before the first draw.

`three_random.jpg`: the test on three random views, photograph left, result right, **altered by algorithm**; none passed.
Record in `three_random.json`. Photographs: Panoramax, CC BY-SA 4.0 (Hamburg by mbuege, Zurich by OneOSMUser) and
etalab-2.0 (Marseille, ville de marseille); this sheet is CC BY-SA 4.0. `automatic.jpg` shows two development views, Paris
and Lille, made the same way (Panoramax, etalab-2.0; pictures ee0f0c46-7667-4b01-a95c-897a62a4b6c0 and
c0dffa85-8d8b-4928-80ff-38c24a5a059d).
