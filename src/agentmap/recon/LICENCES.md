# Licences checked for reconstruction

Read from the licence files and model cards themselves on 24 December 2026. "Used" means this code depends on it.
Weights change licence: two sets below became stricter during 2026. Pin a revision and keep a copy of its licence.

| what | code | weights | commercial | here |
|---|---|---|---|---|
| COLMAP / pycolmap | BSD-3 | none | yes | used |
| OpenCV, SciPy, Numba, Open3D | Apache-2.0, BSD, BSD, MIT | none | yes | used |
| MapAnything `facebook/map-anything-apache` | Apache-2.0 | Apache-2.0 | yes | candidate with a graphics card |
| MapAnything `facebook/map-anything` | Apache-2.0 | CC BY-NC | no | never |
| VGGT `VGGT-1B-Commercial` | VGGT licence | gated, use restrictions passed on | conditional | not used |
| VGGT `VGGT-1B`, `VGGT-Omega` | VGGT licence, FAIR | non-commercial | no | never |
| Depth Anything 3 `DA3-SMALL`, `DA3-BASE`, `DA3METRIC-LARGE` | Apache-2.0 | Apache-2.0 | yes | candidates |
| Depth Anything 3 `DA3-LARGE-1.1` | Apache-2.0 | card says Apache, repository says CC BY-NC | unclear | avoid |
| Depth Anything 3 giant, nested | Apache-2.0 | CC BY-NC | no | never |
| MoGe-2 | MIT | CC BY-NC-SA since 11 Dec 2026, MIT before | no | never |
| Pi3, DUSt3R, MASt3R, UniDepth V2, Depth Pro, UniK3D, DAP | mixed | non-commercial | no | never |
| EoMT small, COCO panoptic | MIT | MIT | yes | candidate for people, vehicles, sky |
| ALIKED with LightGlue | BSD-3, Apache-2.0 | same | yes | candidate matcher |
| LoMa `commercial_loma_*` | MIT | trained on commercially licensed data | yes | candidate matcher |
| SuperPoint, SegFormer, Mask2Former weights | mixed | non-commercial | no | never |
| OpenMVS, CGAL, YOLO (Ultralytics), INRIA splatting | AGPL, GPL, AGPL, non-commercial | | no | never |

Not settled: whether the terms of training data (COCO and others) reach the weights. That is a legal question.
