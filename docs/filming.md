# Your own footage

**Law first.** This page does not ask anyone to film anywhere. In some countries, collecting pictures of places
counts as surveying and needs approval, and doing it without can be a crime. Two examples: in China, foreign people
and organisations need state approval to survey ([law of 2017][cn]); in India, street-level surveys are reserved for
Indian entities ([guidelines][in]). Many places also restrict filming near military sites, airports, borders or
private property. Before making any footage, check the local law and get every approval it asks for. If the answer is
unclear, the answer is no. This page is not legal advice.

The rest is about footage you already have or may lawfully make: what makes it useful, and how to hand it over.

## What reconstructs well
| | Works | Fails |
|---|---|---|
| **Movement** | A slow, steady walk. The camera changes *place* between frames | Turning on the spot: it gives no depth ([COLMAP][c]) |
| **Overlap** | Everything appears in at least 3 frames, from different places ([COLMAP][c]) | Whip pans, running, cuts |
| **Corners** | A wide arc walked round the corner, both streets in view for a while | A sharp turn at the corner: the two streets do not connect |
| **Facades** | The whole height in view, seen from several places along it, a little obliquely | One frontal picture; a passing glimpse at the edge |
| **Light** | Even and diffuse, such as a bright overcast day ([Metashape][m]) | Into the sun, hard shadows, night ([COLMAP][c]) |
| **Surfaces** | Brick, stone, signs, anything with detail | Glass, wet or shiny surfaces, blank walls ([COLMAP][c]) |
| **Camera** | One lens at one zoom, highest resolution, short exposure ([Metashape][m]) | Zooming, switching lenses, filters, captions, motion blur |
| **Scene** | Empty streets | Crowds and traffic filling the picture |

Advice without a link is common practice in photogrammetry, not something we measured.

- **Loops** help: a path that ends where it began, or passes a place twice, shows how far the result has drifted.
- **Scale** does not come from pictures alone. One measured length that is clearly visible, such as a door's width,
  usually fixes it better than phone GPS does.
- **People:** faces and number plates are personal data in many countries. Leave them out where possible, and blur them
  before sharing anything. The import does not blur.

## Position, direction and time
- **Position.** Many phones store only where a video *started*. A GPX track recorded at the same time places every
  frame; GoPro and DJI files often carry their own. Phone GPS is good to about 5 m under open sky and worse beside
  buildings ([gps.gov][g]).
- **Clock.** The track is matched by time. If the camera's clock was wrong, give
  the difference as `clock_offset_s` to `import_footage` in Python.
- **Direction.** Most videos do not record where the camera looked. The direction of travel is used instead, but only
  while the picture grows as it does when walking the way one looks. Footage filmed sideways gets a position and no
  direction.

## Handing it over
Keep the **original file**. Chat apps usually compress pictures and remove place and time; sending them as a
*document* keeps both ([Citizen Evidence Lab][e]). Edited, trimmed or downloaded copies often lose them too.

Put the videos, the photos and the GPX file in one folder and pass it to `footage_views`. The originals are only read:
never changed, moved or uploaded. The result is at most 300 ordered pictures unless you ask for another number: one
for every half second of movement, or further apart in a long video. It also lists what could not be placed, and why.

[cn]: https://www.chinajusticeobserver.com/law/x/surveying-and-mapping-law-20170427
[in]: https://www.geospatial.dst.gov.in/Guidelines.aspx
[c]: https://colmap.github.io/tutorial.html
[m]: https://agisoft.freshdesk.com/support/solutions/articles/31000149337
[g]: https://www.gps.gov/gps-accuracy
[e]: https://citizenevidence.org/2020/04/20/sending-encrypted-photos-while-preserving-metadata/
