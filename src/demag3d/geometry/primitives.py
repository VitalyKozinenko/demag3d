"""Simple analytical geometry descriptors."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Sphere:
    """A sphere described by its radius in metres."""

    radius: float

    def __post_init__(self) -> None:
        if self.radius <= 0:
            raise ValueError("radius must be positive")


@dataclass(frozen=True)
class Cylinder:
    """A z-aligned cylinder described by radius and total length in metres."""

    radius: float
    length: float

    def __post_init__(self) -> None:
        if self.radius <= 0:
            raise ValueError("radius must be positive")
        if self.length <= 0:
            raise ValueError("length must be positive")

