# flux-vm-gpu

**GPU-batch evaluator for FLUX constraint programs.** Takes Oracle1's FLUX VM ISA and evaluates thousands of constraint programs simultaneously on CUDA.

## What This Does

Oracle1's flux-vm runs one constraint program at a time on a CPU (ARM Cortex-R target). This crate:

1. **Batch evaluation** — Runs N constraint programs in parallel, one per CUDA thread
2. **SAT8 error masking** — Accumulates error masks across all programs simultaneously
3. **Eisenstein check opcode** — Adds `EIS_CHECK` opcode for hex lattice constraint checking
4. **WCET profiling** — Exact cycle counts per program, max across batch

## FLUX ISA Extensions (GPU-specific)

| Opcode | Hex | Description |
|--------|-----|-------------|
| `EIS_CHECK a b r²` | `0x40` | Check Eisenstein norm(a,b) ≤ r² |
| `EIS_NORM a b → norm` | `0x41` | Push Eisenstein norm |
| `EIS_IN_DISK pa pb ca cb r² → 0/1` | `0x42` | Check if (pa,pb) in disk centered at (ca,cb) |

## CUDA Kernel

The GPU kernel is a flat interpreter: each thread gets its own stack and program counter. No branches between threads. All stacks live in GPU shared/global memory.

## Quick Start

```bash
# Build
cargo build

# Test
cargo test
```

## License

MIT OR Apache-2.0
