"""Evaluation contracts that both the training modules and the downstream rail depend on.

These four modules used to live in ``src/downstream/``, which made the package
graph cyclic: ``modules`` and ``pipeline`` imported *upward* into ``downstream`` for metric
definitions and identity helpers, while ``downstream`` imported *downward* into both. Two
elementary cycles (``modules <-> downstream`` and ``pipeline <-> downstream``) came from exactly
six import statements, and they are what stopped ``downstream`` from being a package in its own
right.

They belong here because they are layer-0 by nature -- definitions, not orchestration:

* ``metrics``           -- the DSC/NSD definitions themselves
* ``seg_reduction``     -- the one reduction from per-case, per-class values to a cohort number
* ``metrics_io``        -- the machine-readable metrics record contract
* ``resolved_identity`` -- run identity and comparison identity

Nothing here may import ``modules``, ``pipeline`` or ``downstream``. That is the invariant that
keeps the graph acyclic, and ``tests/test_package_layering.py`` enforces it.
"""
