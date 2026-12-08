---
name: mserversim-adapter-development
description: Add, modify, or verify an MServerSim compute or communication simulator adapter, including backend request mapping, dispatch registration, result provenance, caching, and tests. Use when changing src/adapters, integrating a new simulator, or changing AIConfigurator, MComm, analytical, or Gem5 adapter behavior. For building and running experiments with existing backends, use mserversim-development instead.
---

# MServerSim Adapter Development

Treat the checked-out repository as the source of truth. Keep simulator-specific code in `src/adapters/`; do not put backend protocols in `src/core.py` or `src/utils/concurrency/`.

## Choose a Workflow

### Modify an Existing Adapter

Use this path when changing AIConfigurator, MComm, Analytical, or Gem5 behavior. Read the selected adapter and its callers first, preserve the established request/result shape, then add regression tests for the changed behavior. Do not change the dispatch boundary unless the backend name or operation classification changes.

### Add a New Adapter

1. Read [adapter-contract.md](references/adapter-contract.md) completely and inspect the closest existing adapter for the selected backend type.
2. Define a request dataclass and implement `build_<backend>_simulation_request(...)` plus `run_<backend>_simulation(...)` in `src/adapters/<backend>_adapter.py`.
3. Register a compute backend only in `WorkloadAdapter._run_compute_simulator`, or a communication backend only in `WorkloadAdapter._run_communication_simulator`.
4. Keep collective expansion, traffic-plan construction, backend invocation, parsing, caching, and provenance inside the adapter.
5. Add focused tests for request mapping, successful result conversion, invalid inputs, and dispatch. Do not make unit tests require Docker or a long external simulation.

Use `scripts/scaffold_simulator_adapter.py` only to create a new starting file. It refuses to overwrite an existing adapter.

```bash
./MServerSim skills/mserversim-adapter-development/scripts/scaffold_simulator_adapter.py \
  --name foosim --kind compute
```

Before registering a backend name in a simulation config, ensure the adapter implementation and its tests are complete.
