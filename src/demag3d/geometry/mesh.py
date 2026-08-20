"""Triangular surface meshes for numerical surface solvers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class TriangleMesh:
    """A closed triangular surface mesh with outward-oriented faces.

    Face indices may use an integer dtype or a real floating dtype whose
    finite values are exactly integral. Face normals follow the supplied
    winding and are not silently reoriented. This container does not prove
    closure, consistent orientation, or manifoldness.
    """

    vertices: NDArray[np.float64]
    faces: NDArray[np.int64]

    def __init__(self, vertices: ArrayLike, faces: ArrayLike) -> None:
        vertex_array = np.array(vertices, dtype=float, copy=True)
        supplied_faces = np.array(faces, copy=True)
        if vertex_array.ndim != 2 or vertex_array.shape[1] != 3:
            raise ValueError("vertices must have shape (n_vertices, 3)")
        if not np.all(np.isfinite(vertex_array)):
            raise ValueError("vertices must contain only finite values")
        if supplied_faces.ndim != 2 or supplied_faces.shape[1] != 3:
            raise ValueError("faces must have shape (n_faces, 3)")
        if not (
            np.issubdtype(supplied_faces.dtype, np.integer)
            or np.issubdtype(supplied_faces.dtype, np.floating)
        ):
            raise TypeError("faces must contain real integer indices")
        if np.issubdtype(supplied_faces.dtype, np.floating) and (
            not np.all(np.isfinite(supplied_faces))
            or not np.all(supplied_faces == np.floor(supplied_faces))
        ):
            raise ValueError("faces must contain finite integer indices")
        if supplied_faces.size and (
            np.any(supplied_faces < 0)
            or np.any(supplied_faces >= len(vertex_array))
        ):
            raise ValueError("faces contain an invalid vertex index")
        face_array = supplied_faces.astype(np.int64, copy=True)
        face_vertices = vertex_array[face_array]
        area_vectors = np.cross(
            face_vertices[:, 1] - face_vertices[:, 0],
            face_vertices[:, 2] - face_vertices[:, 0],
        )
        if np.any(np.linalg.norm(area_vectors, axis=1) == 0.0):
            raise ValueError("faces must not contain degenerate triangles")
        vertex_array.setflags(write=False)
        face_array.setflags(write=False)
        object.__setattr__(self, "vertices", vertex_array)
        object.__setattr__(self, "faces", face_array)

    @property
    def face_centroids(self) -> NDArray[np.float64]:
        """Return the arithmetic centroid of every triangular face."""

        return np.mean(self.vertices[self.faces], axis=1)

    @property
    def face_areas(self) -> NDArray[np.float64]:
        """Return the area of every triangular face."""

        return 0.5 * np.linalg.norm(self._face_area_vectors(), axis=1)

    @property
    def face_normals(self) -> NDArray[np.float64]:
        """Return unit face normals determined by the supplied winding."""

        area_vectors = self._face_area_vectors()
        return area_vectors / np.linalg.norm(area_vectors, axis=1)[:, None]

    def _face_area_vectors(self) -> NDArray[np.float64]:
        face_vertices = self.vertices[self.faces]
        return np.cross(
            face_vertices[:, 1] - face_vertices[:, 0],
            face_vertices[:, 2] - face_vertices[:, 0],
        )
