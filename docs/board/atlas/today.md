# What the average home gets today: method

Written on 25 December 2026, before the first result was computed. Changes after that are listed at the end.

**The question:** take any person on Earth at random. What open material does an agent have of the square kilometre they live in?

1. **People** as in `method.md`: GHS-POP, epoch 2025, squares of about 1 km. Every person counts once.
2. **Covered or claimed.** The areas are those of Overhead's catalogue and Ground's sources as they stand in the repository.
   *Covered*: the publisher's product covers a country, a state or an outline drawn from its own record.
   *Claimed*: the repository holds only a bounding box, a polygon of four corners, or the source's own note says that places inside
   the area are empty. A claim never counts as covered; it has a column of its own. Each exception is listed with its reason in
   `atlas/today.py`.
3. **A square is covered** if its centre lies in the area. Two things are finer than a square and count by share: the 384 m tiles of
   Satellogic (share of the ground) and street pictures (share of the street length).
4. **What is counted**
   - (a) a *photograph* from above at 30 cm or better, at 1 m or better; else only 10 m. Shaded relief is no photograph. Where
     a publisher gives its finest pixel for towns and a coarser one for the country, the finest is a claim.
   - (b) *outlines*: Overture's map is worldwide, how complete it is was never counted by people: a claim everywhere.
     *Measured heights*: airborne laser or a national record of building heights. Floors times three metres are not measured.
   - (c) the city's own 3D model *with its textures*; plain models beside it.
   - (d) *street*: share of the square's streets with any picture within 100 m, whichever street it is on; walkable ones apart.
   - (e) *nothing but 10 m*: none of (a) to 1 m, (b) measured heights, (c), (d). Outlines do not lift a home out of (e). Where
     two shares meet in one square the larger one counts, as if they lay on top of each other.
5. **Not counted, because the repository holds no list of their places:** OpenAerialMap, Maxar and Planet disaster pictures.
   They would lower (e). Nothing was asked for at any place: a square in the catalogue may still turn out blank, which would
   raise (e). `overhead/reach.py` asks for real pictures and is the test of this table.
6. **The list of cities** ranks urban centres of GHS-UCDB by people in (e), claims counted as nothing, among countries shown.

**Changes**
- 26 December 2026, after the first result: point 5 no longer holds. Overhead gave a list of 55,381 single pictures (OpenAerialMap, Maxar,
  Vantor, Planet; as of 25 December, `overhead.dynamic.outlines()`). They count by share of the ground, 64 points to a square, as *claims* by
  the rule of point 2: Overhead's own note says that pictures can be empty towards their edges, and that the files were not checked. They have
  rows of their own, and pictures without commercial use are told apart. The headline counts claims as nothing and did not move.
