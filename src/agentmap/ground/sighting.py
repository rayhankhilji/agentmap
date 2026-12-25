"""The height of a building from one street photo: the foot of a wall and the roof edge above it, as two pixels.

The foot alone gives a rough distance, from how far it lies under the horizon and how high a camera usually is. The
map gives precise distances, but to several walls in that direction, and the heading of a photo is often some
degrees off. Together they settle which wall it is and how far away; the rest is one triangle. Many cameras are
drawn within what is known about this one, each is weighed by how well the map agrees with the foot, and the answer
is the spread of heights that remains. Where no mapped wall fits, there is no answer.
"""

from __future__ import annotations

import numpy as np

from agentmap.core import AgentMapError, Evidence, Provenance, View

from .locate import Surroundings, _crossings, around
from .model import VAGUE, Quantity
from .photo import Photo, _axes, _camera_rays

KIND = "sightings"  # workspace records, read by `survey`
LENS = (2.1, 0.4)  # metres above the ground: a hand, a helmet, a car roof
HEADING, TILT = 5.0, 4.0  # degrees, one sigma, of what comes with a photo
SLOPE = 0.015  # one-sigma gradient of the street between camera and wall
AGREE = 0.12  # one-sigma relative difference between the distances to one wall from the foot and from the map
UNMAPPED = 0.03  # weight of "this wall is not on the map" against a mapped wall that fits perfectly
HIDDEN = 0.1  # weight of a wall for every other building on the map before it: its foot should not be visible
REACH = 300.0
DRAWS = 4000


def height_in_view(
    view: View,
    top: tuple[float, float],
    foot: tuple[float, float],
    image,
    here: Surroundings | None = None,
) -> Quantity:
    """Height above ground of the roof edge at pixel `top` = (u, v), u to the right and v down.

    `foot` is where the same wall meets the ground, straight below; where a car hides it, the place it must be.
    `image` is the picture; the tilt of the camera is found from the vertical edges in it, and without enough of
    them there is no answer. The id of the result starts with the id of the building; `line` runs from the camera to the
    wall.
    """
    camera = view.camera
    if camera.position is None or camera.heading is None:
        raise AgentMapError(f"{view.id} does not say where it was taken or where it looks")
    here = here or around(camera.position, REACH)
    tilt = {k: (getattr(camera, k) or 0.0, TILT) for k in ("pitch", "roll")}
    photo = Photo.from_view(view, here.frame, heading=(camera.heading, HEADING), **tilt)
    if photo.hfov is None:
        raise AgentMapError(f"{view.id} does not know its field of view")
    photo = photo.level(
        image
    ).photo  # raises when it cannot: a recorded tilt alone is off by up to ten degrees

    rng = np.random.default_rng(0)
    state = rng.multivariate_normal(photo._mean(), photo.cov, DRAWS)
    turn = _axes(*state[:, :3].T)

    def ray(pixel):
        """Heading as a unit vector (east, north), and the slope upwards."""
        u, v = rng.normal(pixel, photo.pick_px, (DRAWS, 2)).T
        own = _camera_rays(photo.projection, photo.width, u, v, state[:, 3], state[:, 7], state[:, 8])
        r = np.einsum("nij,nj->ni", turn, own)
        level = np.hypot(r[:, 0], r[:, 1])
        return r[:, :2] / level[:, None], r[:, 2] / level

    (_, down), (toward, up) = ray(foot), ray(top)
    if np.median(up) <= np.median(down):
        raise AgentMapError("the top must be higher in the picture than the foot")
    known = camera.height_above_ground_m
    lens = np.maximum(rng.normal(*((known, 0.1 * known) if known else LENS), DRAWS), 0.5)
    down = down + rng.normal(0, SLOPE, DRAWS)  # the street rises or falls towards the wall
    below = down < -1e-3
    if below.mean() < 0.2:
        raise AgentMapError("the foot is at the horizon or above it, so its distance cannot be told")
    rough = np.where(below, lens / -np.minimum(down, -1e-3), np.inf)

    # Every mapped building along each ray, at its nearest wall, against the distance the foot gives.
    ends, owner = here._walls()
    away = np.full((DRAWS, len(here.buildings)), np.inf)
    for k in range(DRAWS):
        if not below[k] or not len(owner):
            continue
        t = _crossings(*state[k, 4:6], toward[k, :1], toward[k, 1:], ends)[0]
        np.minimum.at(away[k], owner, t)
    with np.errstate(divide="ignore", invalid="ignore"):
        miss = np.where(away < REACH, np.log(away / rough[:, None]), np.inf) / AGREE
    before = away.argsort(axis=1).argsort(axis=1)
    weight = np.column_stack(
        [np.exp(-0.5 * miss**2) * HIDDEN**before, np.where(below & (rough < REACH), UNMAPPED, 0)]
    )
    if weight.sum() < 1:
        raise AgentMapError("nothing in this direction fits the foot; point where the wall meets the ground")
    which = int(weight.sum(axis=0).argmax())
    distance = np.column_stack([np.where(np.isfinite(away), away, 0), np.where(below, rough, 0)])
    # Measured from the foot, so that the slope of the street and the height of the lens count once.
    h = distance * (up - down)[:, None]
    keep = weight > 0
    order = np.argsort(h[keep])
    share = np.cumsum(weight[keep][order])
    low, under, value, over, high = h[keep][order][
        np.searchsorted(share / share[-1], [0.025, 0.16, 0.5, 0.84, 0.975])
    ]
    if which == len(here.buildings):
        raise AgentMapError(
            f"no wall on the map fits a foot {np.median(rough[below]):.0f} m away in this direction, so nothing "
            "gives a sound distance; try the same building from another picture"
        )
    if high > VAGUE * low:
        raise AgentMapError(
            f"this picture cannot tell the height: anything from {low:.0f} to {high:.0f} m fits. Take a picture from "
            "nearer, or one where the foot of the wall is in plain sight"
        )
    far = np.average(distance[:, which], weights=weight[:, which])
    at = np.average(state[:, 4:6] + toward * distance[:, [which]], weights=weight[:, which], axis=0)
    made = view.provenance
    return Quantity(
        id=f"{here.buildings[which].id}/height/{view.id}",
        what="height",
        value=round(float(value), 1),
        error=round(max(float(over - under) / 2, 1.0), 1),
        range95=(round(float(low), 1), round(float(high), 1)),
        evidence=Evidence.DERIVED,
        provenance=Provenance(
            source=made.source,
            source_id=made.source_id,
            url=made.url,
            license=made.license,
            captured_at=made.captured_at,
            parents=[view.id, *made.parents],
        ),
        line=[camera.position, here.frame.to_world((*at, 0.0))],
        method=f"foot and roof edge of a wall in a photo, {far:.0f} m away on the map",
    )
