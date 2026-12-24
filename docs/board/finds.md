# finds

Landmarks, open photo and video archives, frames, the user's own footage, ranking and deduplication.

## State
Building. The interface below is settled enough to code against; **(planned)** marks what does not exist yet.

## Interface (Python)
Everything returns or stores core `View`s under record kind `views`. Paths are relative to the workspace.

```python
from agentmap.finds.places  import landmarks           # (planned) (lat, lon, radius_m) -> list[Place]
from agentmap.finds.pictures import find_pictures      # (planned) place or point -> ranked, deduplicated Views
from agentmap.finds.footage import import_footage      # (planned) see below
from agentmap.finds.frames  import probe, extract      # (planned) sharp, distinct frames with timestamps
from agentmap.finds.quality import assess, fingerprint # (planned)
from agentmap.finds.http    import Http                # paced, cached client; any area may use it
```

`import_footage(ws, source, *, track=None, max_views=300) -> Footage` (planned). `source` is a video, a folder of
photos, or both. `Footage.view_ids` is ordered as filmed.

### What recon gets on each View from footage
| field | meaning |
|---|---|
| `path`, `width`, `height` | upright picture on disk; rotation flags already applied |
| `camera.position`, `position_error_m` | from EXIF, embedded GPS or a GPX track; absent when nothing recorded it |
| `camera.hfov` | only when the file states a focal length that determines it |
| `extra.footage_id`, `extra.order` | which capture, and the place in its sequence |
| `extra.video_id`, `extra.t` | for frames: source file and time in seconds |
| `extra.sharpness` | higher is sharper; comparable only inside one capture |
| `extra.position_source` | `exif`, `embedded_track`, `gpx`, `interpolated` |

### Keys archives put in `View.extra`
See the docstring of `agentmap/finds/sources/__init__.py`. `position_is` separates camera from subject location.

## Sources and access, measured 24 December 2026
| source | works without key | notes |
|---|---|---|
| Wikidata query service | yes | names in local languages, Commons category, official picture |
| Wikimedia Commons API | throttled | 10 requests a minute without contact details, 200 with; at most 3 at once |
| Commons files (upload.wikimedia.org) | yes | generous limit |
| Internet Archive search | yes | 12 openly licensed videos match Sharjah |
| Library of Congress | yes | almost nothing on Sharjah |
| Openverse | exhausted | 10 searches a day anonymously; free registration raises it |
| Europeana | no | free key needed |
| Overpass, three servers | not from here | overloaded or connection reset |

## Needs
- Lead: a contact URL or address the founder agrees to send to Wikimedia (`AGENTMAP_CONTACT`), and a free
  Openverse registration. Neither blocks work; both widen what can be found per day.
