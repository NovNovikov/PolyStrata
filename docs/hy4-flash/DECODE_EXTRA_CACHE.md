# Hy4.1 experimental decode extra cache

Set `STRATA_HY4_FLASH_DECODE_EXTRA_CACHE=1` in the environment of the
native worker (PowerShell: `$env:STRATA_HY4_FLASH_DECODE_EXTRA_CACHE='1'`).
Unset it or set it to `0` for the same-build baseline. It requires serving on
one discrete CUDA GPU with both `--resident-experts` and
`--resident-experts-full-ram`, partial expert residency, and a successfully
admitted weights bank for durable prefill. Neither Engram placement, the
residual state slab, requested free VRAM, nor the primary expert VRAM budget
changes. Starting a worker with both this and
`STRATA_HY4_FLASH_GPU_GATHER_EXPERTS=1` is rejected; test them separately.

During decoding the existing prefill weights bank holds a disposable victim
cache. It saves displaced primary experts and stages repeated overflow misses.
On an exact hit the worker moves weights device-to-device into the same
destination the ordinary model would have used; compute/graph pointers are not
changed. The immutable FullRAM source is still available for all misses. With
deferred DFly promotion, new L2 entries cannot be admitted by rejected
speculative rows. The prefill bank is reclaimed after the decode supplier
drains, both for whole-layer and short-ring prefill; supplemental entries
become cold again without changing the primary placement or checkpoints. A
failed asynchronous copy/fence prevents further inference in that worker.

Read `HY4_DECODE_EXTRA_CACHE enabled=1` at startup for the primary and
supplemental capacity. Compare `HY4_DECODE_EXTRA_CACHE request` hits/misses,
D2D read and write bytes, evictions, and entries discarded when prefill borrows
the bank. Match those with the real `HY4_FLASH_RESIDENT_DMA request` H2D
bytes. Counter scope is the whole request (including deferred promotions and
any ordinary supplier operations in short continuations), not kernel execution
time. Higher hit rates alone do not guarantee higher generation throughput;
compare native timings and actual output token IDs at the same seed and VRAM
configuration.
