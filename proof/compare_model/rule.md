# Test of compare_model: which buildings, which models, what counts (written 25 December 2026, before any building was seen)

## Buildings, by lot
Random number: the public drand round R named beside the hash of this file, not yet published when the hash is pushed.
- A, France, very regular front: all buildings on OpenStreetMap tagged building=apartments with building:levels >= 5 inside
  Lyon (box 45.72,4.80 to 45.79,4.90), sorted by id.
- B, outside France, narrow old house: all buildings on OpenStreetMap with start_date before 1800 inside Amsterdam's canal ring
  (box 52.360,4.875 to 52.380,4.905), sorted by id.
Pick number: SHA-256 of (randomness + "A" or "B") modulo the count. If fewer than 3 usable pictures of the front exist from
different positions (front not blocked, at least a quarter of the frame), or A has fewer than 6 equal window bays on one
floor, take the next id. Every building passed over is listed with the reason. Nobody looks at the tool's answer before
the building is fixed.

## Models
One right model per building, made by proof without forge: front plane and height from the national laser scan, windows,
doors and floor lines measured on a rectified picture. Checked by hand against a second picture that is not used in the test.
Wrong models, all made from it by script:
 1 windows moved sideways by exactly one bay        5 mirrored left to right
 2 windows moved sideways by half a bay             6 all heights 8 % larger, width unchanged
 3 one floor added, height kept                     7 the whole model 8 % larger
 4 one bay removed, width kept                      8 right model of the other building
 9 right model moved 3 m along the street
Each is compared with the same 3 or more pictures, once.

## What counts
- false pass: a wrong model for which the answer gives no sign that it is wrong: every part within 30 cm, the camera accepted, no
  warning in words. Counted per model and per picture. This is the main result.
- false alarm: the right model, with an accepted camera, called more than 30 cm off in any main part, or refused in all
  pictures.
- refusals are counted apart: honest, but no answer.
- 7 and 9 are absorbed by the camera in principle; the board of forge says so for shared errors. They still count, in
  their own line, with that remark.
