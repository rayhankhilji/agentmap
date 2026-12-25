"""A solved place: cameras, points and how well everything fits. Stored as plain files."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field

from agentmap.core import Frame, Gap, License, Workspace

from .cameras import PosedCamera


class CameraFit(BaseModel):
    """How one picture was placed."""

    view_id: str
    path: str
    width: int
    height: int
    model: str
    params: list[float]
    solved_width: int
    rotation: list[list[float]] = Field(description="World to camera (x right, y down, z forward)")
    centre: list[float] = Field(description="East, north, up in metres in the scene frame")
    points: int = Field(description="3D points seen")
    reprojection_error: float = Field(description="Mean, in milliradians, so sizes and lenses compare")
    moved_m: float | None = Field(default=None, description="Distance from the recorded position")


class Report(BaseModel):
    pictures: int
    placed: int
    points: int
    reprojection_error_mrad: float
    reprojection_error_px: float = Field(description="At the picture size used for solving")
    mean_track: float = Field(description="Pictures per point")
    position_residual_m: dict[str, float] = Field(description="Placed minus recorded: median, p90, max")
    scale_error: float | None = Field(
        description="One sigma, relative, from the spread of recorded positions"
    )
    position_error_m: float | None = Field(description="Expected offset of the scene as a whole, one sigma")
    seconds: dict[str, float] = {}
    notes: list[str] = []


class Scene(BaseModel):
    id: str
    frame: Frame
    cameras: list[CameraFit]
    report: Report
    licenses: list[License]
    gaps: list[Gap] = []

    @property
    def folder(self) -> str:
        return f"files/recon/{self.id}"

    def posed(self, *, max_error: float = 3.0) -> list[PosedCamera]:
        """Cameras fitted well enough to measure with."""
        return [
            PosedCamera(
                c.view_id,
                c.path,
                c.width,
                c.height,
                np.array(c.rotation),
                np.array(c.centre),
                c.model,
                tuple(c.params),
                c.solved_width,
            )
            for c in self.cameras
            if c.reprojection_error <= max_error
        ]

    def points(self, ws: Workspace) -> dict[str, np.ndarray]:
        """Per point `xyz` in the scene frame, `rgb`, `views`, `error` in milliradians, `angle` (degrees)."""
        with np.load(ws.path(f"{self.folder}/points.npz")) as f:
            return {k: f[k] for k in f.files}

    def save(self, ws: Workspace) -> str:
        return ws.write("recon", f"{self.id}/scene.json", self.model_dump_json(indent=1).encode())

    @classmethod
    def load(cls, ws: Workspace, id: str) -> Scene:
        path = ws.path(f"files/recon/{id}/scene.json")
        if not path.exists():
            from agentmap.core import AgentMapError

            known = sorted(p.parent.name for p in (ws.root / "files/recon").glob("*/scene.json"))
            raise AgentMapError(f"no scene {id!r}; scenes here: {', '.join(known) or 'none'}")
        return cls.model_validate(json.loads(path.read_text()))


def write_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray, normals: np.ndarray | None = None) -> None:
    """Binary PLY point cloud, metres, z up."""
    fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    if normals is not None:
        fields += [("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4")]
    fields += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
    data = np.empty(len(xyz), fields)
    for i, k in enumerate("xyz"):
        data[k] = xyz[:, i]
        if normals is not None:
            data["n" + k] = normals[:, i]
    for i, k in enumerate(("red", "green", "blue")):
        data[k] = rgb[:, i]
    names = {"<f4": "float", "|u1": "uchar", "u1": "uchar"}
    head = "ply\nformat binary_little_endian 1.0\n" + f"element vertex {len(xyz)}\n"
    head += "".join(f"property {names[t]} {n}\n" for n, t in fields) + "end_header\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(head.encode() + data.tobytes())
