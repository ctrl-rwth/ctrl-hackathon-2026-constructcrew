"""Log a URDF robot to Rerun 0.22: static link meshes + per-link transforms.

Entity layout (``root`` defaults to ``world/robot``) mirrors the kinematic tree::

    world/robot                          optional base pose (set_base_pose)
    world/robot/base_link                Transform3D (identity, static)
    world/robot/base_link/visual_0       static Transform3D (visual origin) + Mesh3D
    world/robot/base_link/link_1         Transform3D T_base_link_link_1(q)
    world/robot/base_link/link_1/link_2  ...

Meshes are logged **once** as static data; :meth:`RobotLogger.log_joint_state`
only logs one ``Transform3D`` per movable joint. Fixed joints are static.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np
import rerun as rr
import trimesh
from numpy.typing import NDArray

from ctrl_weld.viz.urdf import Geometry, Mat4, UrdfModel, Visual, resolve_uri

log = logging.getLogger(__name__)

DEFAULT_LINK_COLOR = (0.75, 0.75, 0.75, 1.0)
# Formats the Rerun 0.22 viewer can load itself via Asset3D (fallback only).
ASSET3D_SUFFIXES = {".stl", ".obj", ".glb", ".gltf"}


# ------------------------------------------------------------------ geometry


def primitive_to_trimesh(geom: Geometry, sections: int = 32) -> trimesh.Trimesh:
    """Triangle mesh for a URDF box/cylinder/sphere, centred in the visual frame."""
    if geom.kind == "box":
        assert geom.size is not None
        return trimesh.creation.box(extents=geom.size)
    if geom.kind == "cylinder":  # URDF cylinders are centred, along z
        return trimesh.creation.cylinder(
            radius=geom.radius, height=geom.length, sections=sections
        )
    if geom.kind == "sphere":
        return trimesh.creation.icosphere(subdivisions=2, radius=geom.radius)
    raise ValueError(f"not a primitive: {geom.kind!r}")


@functools.lru_cache(maxsize=64)
def _load_mesh_cached(path: str) -> trimesh.Trimesh:
    loaded = trimesh.load(path, force="mesh")
    if not isinstance(loaded, trimesh.Trimesh) or len(loaded.faces) == 0:
        raise ValueError(f"{path}: could not load a triangle mesh")
    return loaded


def load_mesh_file(path: str | Path) -> trimesh.Trimesh:
    """Load STL/OBJ/DAE/... with trimesh (cached), flattening scenes into one mesh.

    Returns a copy, so callers may modify it.
    """
    return _load_mesh_cached(str(Path(path).resolve())).copy()


def geometry_to_trimesh(
    geom: Geometry,
    base_dir: str | Path | None = None,
    package_dirs: Mapping[str, str | Path] | None = None,
) -> trimesh.Trimesh:
    """Mesh (scaled) or primitive geometry as a trimesh in the visual frame."""
    if geom.kind != "mesh":
        return primitive_to_trimesh(geom)
    if geom.filename is None:
        raise ValueError("mesh geometry without filename")
    mesh = load_mesh_file(resolve_uri(geom.filename, base_dir, package_dirs))
    if not np.allclose(geom.scale, 1.0):
        mesh.apply_scale(geom.scale)
    return mesh


def _rgba_u8(color: Sequence[float]) -> NDArray[np.uint8]:
    rgba = np.asarray(list(color) + [1.0] * (4 - len(color)), dtype=np.float64)
    return np.clip(np.round(rgba * 255), 0, 255).astype(np.uint8)


def trimesh_to_mesh3d(
    mesh: trimesh.Trimesh, color: Sequence[float] = DEFAULT_LINK_COLOR
) -> rr.Mesh3D:
    """``rr.Mesh3D`` with per-vertex normals and a uniform albedo colour.

    Vertices are split along sharp edges (``smooth_shaded``) so faceted CAD
    STLs keep crisp edges while curved surfaces shade smoothly.
    """
    shaded = mesh.smooth_shaded if len(mesh.faces) else mesh
    return rr.Mesh3D(
        vertex_positions=np.asarray(shaded.vertices, dtype=np.float32),
        triangle_indices=np.asarray(shaded.faces, dtype=np.uint32),
        vertex_normals=np.asarray(shaded.vertex_normals, dtype=np.float32),
        albedo_factor=_rgba_u8(color),
    )


def transform3d(T: Mat4, **kwargs: object) -> rr.Transform3D:
    """``rr.Transform3D`` (parent from child) from a 4x4 matrix."""
    return rr.Transform3D(
        translation=np.asarray(T[:3, 3], dtype=np.float32),
        mat3x3=np.asarray(T[:3, :3], dtype=np.float32),
        **kwargs,  # type: ignore[arg-type]
    )


# -------------------------------------------------------------------- logger


class RobotLogger:
    """Logs a :class:`UrdfModel` under ``root`` and streams joint states.

    ``color``/``alpha`` override the URDF materials, e.g. for a planned-pose
    ghost: ``RobotLogger(model, root="world/plan_ghost", color=(0.2, 0.6, 1.0),
    alpha=0.35)``. Note: the 0.22 viewer may render alpha < 1 meshes opaque;
    the tint still distinguishes the ghost.
    """

    def __init__(
        self,
        model: UrdfModel,
        root: str = "world/robot",
        *,
        color: Sequence[float] | None = None,
        alpha: float | None = None,
        package_dirs: Mapping[str, str | Path] | None = None,
        axes_links: Iterable[str] = (),
        axis_length: float = 0.1,
        recording: rr.RecordingStream | None = None,
    ) -> None:
        self.model = model
        self.root = root.rstrip("/")
        self.color = tuple(color) if color is not None else None
        self.alpha = alpha
        self.package_dirs = package_dirs
        self.axes_links = list(axes_links)
        self.axis_length = axis_length
        self.recording = recording
        self.paths: dict[str, str] = {}
        for name in model.order:
            parent = model.parent_joint.get(name)
            prefix = self.paths[parent.parent] if parent is not None else self.root
            self.paths[name] = f"{prefix}/{rr.escape_entity_path_part(name)}"
        self._movable = [
            (child, j) for child, j in model.parent_joint.items() if j.movable
        ]
        self._static_logged = False

    def entity_path(self, link: str) -> str:
        return self.paths[link]

    def _visual_color(self, visual: Visual) -> tuple[float, ...]:
        rgba = list(self.color or visual.color or DEFAULT_LINK_COLOR)
        rgba = (rgba + [1.0])[:4] if len(rgba) == 3 else rgba[:4]
        if self.alpha is not None:
            rgba[3] = self.alpha
        return tuple(rgba)

    def _log_visual(self, path: str, visual: Visual) -> None:
        rec = self.recording
        try:
            mesh = geometry_to_trimesh(
                visual.geometry, self.model.base_dir, self.package_dirs
            )
        except (OSError, ValueError, KeyError, ImportError) as exc:
            # Unreadable for trimesh (e.g. DAE without pycollada): try the
            # viewer's own loader, else skip the visual.
            geom = visual.geometry
            fallback = None
            if geom.kind == "mesh" and geom.filename:
                try:
                    p = resolve_uri(
                        geom.filename, self.model.base_dir, self.package_dirs
                    )
                    if p.suffix.lower() in ASSET3D_SUFFIXES and p.exists():
                        fallback = p
                except FileNotFoundError:
                    pass
            if fallback is None:
                log.warning("skipping visual %s: %s", path, exc)
                return
            T = visual.origin.copy()
            T[:3, :3] = T[:3, :3] @ np.diag(geom.scale)
            rr.log(path, transform3d(T), static=True, recording=rec)
            rr.log(
                path,
                rr.Asset3D(
                    path=fallback, albedo_factor=_rgba_u8(self._visual_color(visual))
                ),
                static=True,
                recording=rec,
            )
            return
        rr.log(path, transform3d(visual.origin), static=True, recording=rec)
        rr.log(
            path,
            trimesh_to_mesh3d(mesh, self._visual_color(visual)),
            static=True,
            recording=rec,
        )

    def log_static(self) -> None:
        """Log link visuals and fixed-joint transforms once (static)."""
        rec = self.recording
        rr.log(
            self.paths[self.model.root],
            transform3d(np.eye(4)),
            static=True,
            recording=rec,
        )
        for name in self.model.order:
            joint = self.model.parent_joint.get(name)
            if joint is not None and not joint.movable:
                rr.log(
                    self.paths[name],
                    transform3d(joint.origin),
                    static=True,
                    recording=rec,
                )
            for i, visual in enumerate(self.model.links[name].visuals):
                self._log_visual(f"{self.paths[name]}/visual_{i}", visual)
        for name in self.axes_links:
            rr.log(
                f"{self.paths[name]}/axes",
                rr.Transform3D(axis_length=self.axis_length),
                static=True,
                recording=rec,
            )
        self._static_logged = True

    def set_base_pose(self, T_world_root: Mat4, static: bool = True) -> None:
        """Place the robot root link in the parent (world) frame."""
        rr.log(
            self.root,
            transform3d(T_world_root),
            static=static,
            recording=self.recording,
        )

    def log_joint_state(
        self,
        q: Mapping[str, float],
        time: float | None = None,
        timeline: str = "time",
    ) -> None:
        """Update the movable-link transforms for joint positions ``q`` [rad, m].

        ``time`` [s] sets ``timeline`` first; otherwise the recording's current
        time is used. Joints missing from ``q`` are at 0. Meshes are not resent.
        """
        if not self._static_logged:
            self.log_static()
        rec = self.recording
        if time is not None:
            rr.set_time_seconds(timeline, time, recording=rec)
        for child, joint in self._movable:
            T = joint.transform(self.model.joint_position(joint, q))
            rr.log(self.paths[child], transform3d(T), recording=rec)

    def log_trajectory(
        self,
        times: Sequence[float],
        positions: NDArray[np.float64],
        joint_names: Sequence[str] | None = None,
        timeline: str = "time",
    ) -> None:
        """Log a whole trajectory at once with ``rr.send_columns`` (fast replay).

        ``positions`` is (T, n) for ``joint_names`` (default: actuated joints).
        """
        if not self._static_logged:
            self.log_static()
        names = list(joint_names or self.model.joint_names)
        positions = np.asarray(positions, dtype=np.float64).reshape(
            len(times), len(names)
        )
        for child, joint in self._movable:
            mats = np.empty((len(times), 3, 3), dtype=np.float32)
            trans = np.empty((len(times), 3), dtype=np.float32)
            for k in range(len(times)):
                q = dict(zip(names, positions[k], strict=True))
                T = joint.transform(self.model.joint_position(joint, q))
                mats[k], trans[k] = T[:3, :3], T[:3, 3]
            rr.send_columns(
                self.paths[child],
                indexes=[rr.TimeSecondsColumn(timeline, list(times))],
                columns=rr.Transform3D.columns(translation=trans, mat3x3=mats),
                recording=self.recording,
            )
