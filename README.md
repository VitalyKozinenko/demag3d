# demag3d

`demag3d` is a scientific Python package for calculating demagnetizing fields
and distant dipolar fields in magnetized samples of arbitrary geometry.

The project is currently at an early validation stage. Version 0.1 assumes
uniform magnetization and provides analytical sphere and finite-cylinder
references plus a prototype triangle-centroid surface solver. The prototype
has been numerically validated against the sphere and finite-cylinder axial
solutions. It is intended for geometry, sign, API, and convergence validation
rather than accurate near-surface fields.

## Installation

Python 3.12 or newer is required. From the repository root, create and activate
the environment of your choice, then run:

```console
python -m pip install -e ".[dev]"
```

## Tests

```console
pytest -q
```

The field conventions and definitions used by the package are specified in
[`docs/PHYSICS.md`](docs/PHYSICS.md).
