# demag3d

`demag3d` is a scientific Python package for calculating demagnetizing fields
and distant dipolar fields in magnetized samples of arbitrary geometry.

The project is currently at an early validation stage. Version 0.1 assumes
uniform magnetization and provides analytical sphere and finite-cylinder
references plus interfaces for later triangular-surface solvers. No numerical
surface solver is implemented yet.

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

