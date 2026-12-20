# Developer Documentation (`docs/developer/`)

Engineering documentation for `alfa.rs` contributors and maintainers, organized orthogonally into **living design docs** (`architecture/`, `specifications/`, `algorithms/`), an **append-only decision timeline** (`decisions/`), and **internal reference notes** (`reference/`).

| Directory | Scope |
|---|---|
| [Architecture](architecture/overview.md) | 21-crate L0→L4 workspace DAG, [per-module target architectures](architecture/modules/README.md) ([L0](architecture/modules/l0/README.md) · [L1](architecture/modules/l1/README.md) · [L2](architecture/modules/l2/README.md) · L3 [`audit`](architecture/modules/l3/alfars-audit.md) / [`warehouse`](architecture/modules/l3/alfars-warehouse.md) / [`mine`](architecture/modules/l3/alfars-mine.md) / [`lab`](architecture/modules/l3/alfars-lab.md) / [`distributed`](architecture/modules/l3/alfars-distributed.md) · L4 [`alfars`](architecture/modules/l4/alfars.md) / [`alfars-server`](architecture/modules/l4/alfars-server.md) / [`alfars-cli`](architecture/modules/l4/alfars-cli.md) / [`alfars-py`](architecture/modules/l4/alfars-py.md)), [verification & oracles](architecture/verification-and-oracles.md), [engineering workflow](architecture/engineering-workflow.md), and [upstream math/tree/stats migration checklist (WIP)](architecture/upstream-math-migration-checklist.md) |
| [Specifications](specifications/README.md) | Public interface contracts, invariants, truth tables, and wire/serialization specifications |
| [Algorithms](algorithms/README.md) | Computer-science algorithms, data structures, indexing, complexity, and memory layouts |
| [Decisions](decisions/README.md) | Append-only timeline of irreversible architecture, specification, and algorithm trade-offs (`ADR-001`–`ADR-025`) |
| [Reference](reference/lob-experiment.md) | Financial/mathematical model references ([`finmath-models.md`](reference/finmath-models.md), [`lob-experiment.md`](reference/lob-experiment.md)) |
