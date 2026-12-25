# Experiments behind the first relit street

Rough scripts, kept so the result can be repeated; they become `agentmap.atmosphere` functions next. They need a
folder in `LAB` with `hd/<id>.jpg` (the panorama), `hf/` (model weights) and `w/`. In order: `pano.py` (depth and
materials per view), `win.py` (windows, not finished once yet), `build.py`, `golden.py`, `dev.py`.
`nets.py`, `pano.py` and `win.py` need torch, transformers and depth-anything-3 (installed without its dependencies).

`paris_golden_hour.jpg`: above, the photo as taken; below, **altered by algorithm**: the same view with the light of
8 May 2025, 20:20 local time, under a clear sky. Source: Panoramax picture `ee0f0c46-7667-4b01-a95c-897a62a4b6c0`,
"Immergis pour la Ville de Paris", Licence Ouverte / Open Licence 2.0 (etalab-2.0).
