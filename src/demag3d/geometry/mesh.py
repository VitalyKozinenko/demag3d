"""Triangular surface mesh interface for future numerical solvers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class TriangleMesh:
    """A closed triangular surface mesh with outward-oriented faces.

    Face indices may use an integer dtype or a real floating dtype whose
    finite values are exactly integral. This STEP S2 container validates only
    array shapes and index bounds. It does not prove closure, orientation,
    manifoldness, or non-degeneracy.
    """

    vertices: NDArray[np.float64]
    faces: NDArray[np.int64]

    def __init__(self, vertices: ArrayLike, faces: ArrayLike) -> None:
        vertex_array = np.asarray(vertices, dtype=float)
        supplied_faces = np.asarray(faces)
        if vertex_array.ndim != 2 or vertex_array.shape[1] != 3:
            raise ValueError("vertices must have shape (n_vertices, 3)")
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
        face_array = supplied_faces.astype(np.int64, copy=False)
        object.__setattr__(self, "vertices", vertex_array)
        object.__setattr__(self, "faces", face_array)
