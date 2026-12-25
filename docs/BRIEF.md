# What we are building

**Agent Map makes the real world usable by agents.** Ask for a place and get what is needed to rebuild, draw,
simulate or understand it: every useful angle, true dimensions, materials, light, and 3D, each with its source.

## The heart of it: Street View for agents
In the founder's words: "basically Google Maps Street View, for agents". Everything else is an instrument that hangs
off this. If only one thing is wonderful, it is this loop, in a single call each, with no browser and no clicking:

- **Go** to an address, a landmark or a coordinate.
- **Look** in any direction from there, at any zoom, and get a sharp picture the agent can really see.
- **Move** on: forward, around the corner, along the whole street, or around a building.
- **Collect** all of it: "both sides of this street every 5 metres", "every angle of this facade", as files.
- **Know** at each step where it stands, what it is looking at, when the picture was taken, and where the pictures end.

An agent that has never seen Agent Map should manage this within a minute of installing it. Depth on this loop comes
before breadth anywhere else.

## Scale is the product
The founder on the first working walk: "We need a database at the scale of Street View. This won't be good enough."
A wonderful walk through a few cities is a demo. The goal is a database of the planet. As of 25 December 2026:

| archive | size, as its owner states it | can we use it |
|---|---|---|
| Google Street View | over 280 billion images, 110+ countries | not without a written licence |
| Mapillary | about 3 billion images, 190 countries | open licence; needs our own token, and written approval before any copy of the whole index |
| Panoramax | 126,867,199 pictures, 1.17 million km of sequences | yes, weekly full export of all metadata |
| KartaView | not established | open licence |
| Bing Streetside | reported gone from the public site since October 2025; no announcement found | not without a written licence |

Counts are not comparable one to one: each owner counts differently. The measure that matters is ours: **the share of
the world's streets, weighted by where people live, that an agent can walk, and at what quality.** Three ways to
raise it, all at once: index everything open, license what is closed, and capture what nobody has.

## The problem, as it actually happened
A developer asked a coding agent to recreate a real neighbourhood in Sharjah for a game, exactly as it is. The
agent fought a map website with clicks and screenshots, got a handful of weak pictures, and invented the rest.
A person given a week would have done far better: walked every street, looked up the landmark, found the video
somebody filmed there, counted floors, measured the road, and compared the result with the photos.

We build the instruments that let an agent work like that person, in minutes, through code.

## Who it is for
Anyone whose agent needs a real place: a solo game developer, a film artist, an architect, a studio, a robotics
team. They use it inside the agent they already have, through MCP, a command line, an HTTP API or Python.
We do not provide an agent.

## What we believe
1. **Instruments, not instructions.** Today's models are more creative than any prompt we could write. Tools state
   facts: what they do, return and cannot do. No personas, no "you should", no workflow forced on the agent, no
   hidden text in results. When agents misuse a tool, fix the tool.
2. **Faithful, and honest about it.** The target is one to one. Everything carries its evidence: observed, measured,
   derived or assumed. Where nobody took a photo we say so (`Gap`), because a silent guess is the exact failure
   that made this project necessary. An agent may fill a gap; it must know that it is one.
3. **Jaw-dropping, everywhere it can be.** Quality is the product. Coverage grows by adding sources, never by
   lowering the bar.
4. **Hundreds of angles, by script.** Moving through a place is a function call. "Every view of this facade, by
   month, sorted by sharpness" is one request, not two hundred clicks.
5. **Resourceful sources.** Street imagery first, then whatever a clever person would think of: open photo
   archives, openly licensed video, survey data, elevation, the user's own phone footage.
6. **Algorithms before generation.** Night, rain, sun and season come from physics, geometry and image processing.
   Output is reproducible. No generated pixels pass as real ones.
7. **It improves with use.** With the person's clear consent at the end of a job, an agent can report what was
   missing. Nothing is ever sent silently.

## Where the data stands (measured 24 December 2026)
| question | finding |
|---|---|
| Buildings, about 1.5 x 1.7 km of Sharjah | Overture 1,504 outlines, 94 with a height, 214 with floors; OpenStreetMap 1,460, 231 with either |
| Street photos there | Panoramax 2 in a 6 x 7 km box; KartaView 0 to 3 within 500 m of each of six points |
| Paris | Panoramax answers with high-resolution pictures straight away |
| Mapillary | needs a free token; coverage in Sharjah not measured yet |
| Wikimedia Commons, Openverse | throttled our shared address; register or identify properly, cache, go slowly |
| Elevation | Copernicus 30 m, open, no key |

So outlines are easy, heights and street imagery are the hard part, and coverage differs wildly between cities.
Work out what a place has before promising anything about it.

## Sources we may and may not use
- A source is used the way its terms allow. No scraping around a login, a key, a rate limit or a block.
- **Google Street View and Google 3D Tiles:** the Maps Platform terms (3.2.3) forbid bulk download, storage, and
  creating content from what they return. We do not fetch, store or reconstruct from them. We may link a person to
  the right spot. This only changes with a written licence.
- **YouTube:** its terms restrict downloading. We may find a video and link to it. Frames come from video we may
  download (Wikimedia Commons, suitable Internet Archive items) or files the user provides.
- **Filming:** some countries require approval for collecting geographic pictures, with criminal penalties. We ask nobody
  to film anywhere until the local law is clear.
- Every record keeps its licence. Share-alike follows the picture into what is made from it; exports say so.
- Blurred faces and number plates stay blurred. This is about places, never about finding or following people.

## The proof
Three places, always the same, so progress is visible:
- **Paris**, a street near the Louvre: rich open imagery. Must become breathtaking first.
- **Sharjah**, around 25.3575, 55.3880: poor open imagery. Must become honest and as good as evidence allows.
- **A place of the proof owner's choice** with strong survey data (laser scans), as ground truth for measuring error.

We win when an agent with Agent Map makes something of a real place that people who know it recognise at once,
and the same agent without it cannot.
