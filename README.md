# Spine CT → LMG Comparison — Refactor V1

This first refactor extracts only **input-path handling** from the original
`01_ct_to_stl.py` experiment.

It does **not** load CT voxels, inspect HU values, segment vertebrae, or create
meshes yet.

## Why this first?

Every downstream stage must know exactly which CT case it is operating on. The
old experiment silently selected the first file when multiple NIfTI files were
present. This version rejects ambiguity and can constrain reads to an approved
raw-data directory.

## Run the tests

```powershell
uv run pytest tests/test_io.py -q
```

Expected: `6 passed`.
