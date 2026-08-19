# Instructions for coding agents

- Read `docs/PHYSICS.md` before changing physics-related code.
- Internal units are SI.
- Surface normals point outward.
- Never change field sign conventions without updating documentation and analytical tests.
- `H_demag`, `B_macro`, and `B_DDF` are distinct quantities.
- Every numerical implementation must be validated against analytical reference cases.
- Run the complete pytest suite after modifications.
- Prefer clear, readable scientific code over premature optimization.
- Do not introduce new dependencies without a clear reason.

