# The coverage number: method

Written on 25 December 2026, before the first result was computed. Changes after that are listed at the end with
the reason, and the result before and after.

## The question
**Take any person on Earth at random. Of the streets around their home, what share can an agent walk?**

## The definition
1. **People.** GHS-POP R2023A, epoch 2025, 30 arc-seconds: the population of every square of about 1 km. Every person
   counts once, so a village counts by its people and a desert does not count.
2. **Streets around a home** are the public streets in that person's square, from Overture Maps (made from
   OpenStreetMap): classes trunk, primary, secondary, tertiary, unclassified, residential, living street, pedestrian.
   Left out: motorways (nobody lives on them or can walk there), service ways and driveways, tracks, footpaths, cycle
   ways, steps. Every street is cut into pieces of 10 m.
3. **A picture belongs to one street**: the nearest one, if its centre line is within 15 m. It covers the pieces of
   that street up to 15 m along it in both directions, and nothing on other streets. A car passing a side street has
   not covered the side street.
4. **Tiers of a piece**, best first:
   - *walkable*: a 360 degree panorama of at least 10 pixels per degree covers it. Neighbouring panoramas are then at
     most about 30 m apart along the street, so one can step from one to the next and look around.
     Of these, *sharp*: at least 30 pixels per degree.
   - *photo*: only ordinary photos or coarser panoramas cover it. Something can be seen, but one cannot turn around.
   - *nothing*.
5. **The number** of a square is walkable length divided by street length. The number of a city, a country or the world
   is the average over its people: sum(people x share) / sum(people). A square with people but without a mapped street
   counts as 0, not as missing.
6. **All years count.** The share covered within the last five years is given beside it.

## Rules against flattering ourselves
- Only pictures in our index whose licence lets an agent use them. No picture counted on somebody's statement.
- When a choice was open, the one that gives the lower number was taken: pieces beyond a street's end are not covered
  by a picture before it; a two-way boulevard mapped as two lines is half covered by one drive.
- The streets are all streets of the source in the whole world, not a sample. No extrapolation.
- With every result: what it would be with 10, 20 and 25 m instead of 15, and with the naive rule "any picture within
  15 m, whichever street it is on".
- Cities are the urban centres of GHS-UCDB, drawn by one rule for the whole world, not administrative borders.

## Known weaknesses
- Where OpenStreetMap lacks streets, the share is computed over the mapped ones. This can only matter where pictures
  exist: without pictures the result is 0 either way.
- The population grid is a model from census and satellite data; within a square, people are not located.
- Positions of pictures are wrong by 2 to 5 m as a rule, more between tall buildings. A few belong to the wrong street.
- Whether a picture is blurred, dark or shows a windscreen is unknown to the index.
- Google Street View cannot be measured by this method, as its positions may not be collected.

## Worth of one more kilometre
Filming a street kilometre in a square adds people / street kilometres of that square to the sum. So a square is worth
its **people per kilometre of street not yet walkable**; for a city it is the mean over its squares weighted by that
missing length: people-shares gained per kilometre if the whole city were filmed. Ranked by city and country, with the
kilometres needed. Cities with fewer than 100 km of mapped streets are set apart, because there the map, not the
imagery, is what is missing.

## Changes after 25 December 2026, first version
1. *Sources that state no picture size* (Norway, Chania; written before they were counted). The first version would count
   their panoramas as photos, because the size is unknown. Now the smallest width found when opening a random
   sample of at least 40 of the source's panoramas stands for all of them; the sample is noted in the source's manifest.
   The result is given without and with these sources, so that the effect of this rule is visible.
