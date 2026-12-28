# Programmatic Dependent Launch reference

This reference defines the terminology, handoff points, safety invariants, kernel templates, and verification commands for Programmatic Dependent Launch (PDL). It applies to compute capability 9.0 and newer (`sm_90a`, `sm_100f`, and `sm_120f`). PDL uses the PTX `griddepcontrol` instruction (PTX ISA 9.7.13.4) and the CUDA launch attribute `CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION` in `zig/host/cuda/driver.zig`.

For operator naming and host dispatch layers, read [the operator naming reference](op-naming.md) and [the host runtime architecture reference](host-architecture.md).

## Kernel phases and handoff points

Every PDL kernel runs in three phases separated by two explicit handoff points:

```text
	[1. Pre-wait prologue]
		|
	ACQBULK  (Acquire handoff: nvptx.griddepcontrol(.wait))
		|
	[2. Body]
		|
	PREEXIT  (Release handoff: nvptx.griddepcontrol(.launch_dependents))
		|
	[3. Post-release tail]
```

Use these exact names in code reviews, kernel comments, and design notes:

| Name | PTX instruction | SASS mnemonic | Role |
| --- | --- | --- | --- |
| Pre-wait prologue | None | None | Runs pure register, coordinate, cache-policy, tensormap-prefetch, and shared-memory initialization while the previous grid drains. |
| Acquire handoff | `griddepcontrol.wait` | `ACQBULK` | Blocks the executing warp until the entire previous grid exits and all of its global memory writes are visible. |
| Body | None | None | Executes global memory loads, TMA copies, tensor-core K-loops, reductions, and every non-final tile of a persistent grid. |
| Release handoff | `griddepcontrol.launch_dependents` | `PREEXIT` | Signals the grid scheduler that the next grid on the same stream can launch CTAs onto idle SMs once every CTA in this grid executes `PREEXIT` or exits. |
| Post-release tail | None | None | Writes final global outputs and scales, then deallocates TMEM and runs final cluster synchronization while the next grid runs its Pre-wait prologue. |

## Safety invariants

Every PDL kernel and host selector must obey five invariants.

### Do not access global memory before the Acquire handoff

Never issue a global load, global store, reduction, atomic operation, `cp.async`, TMA load, TMA store, or bulk copy before `ACQBULK`. The rule covers every tensor argument, including weights `B`, `bias`, `residual`, `w`, `r`, `rope`, `qk_scales`, `scale[0]`, and write-only outputs such as `out` in `zig/kernels/elementwise/randn.zig`.

A previous kernel can produce `B` during weight quantization or backward `dW` passes. A caching allocator can also recycle a buffer that the previous kernel still reads, then pass that buffer as `out` to the next kernel.

### Allocate TMEM strictly between Acquire and Release

On `sm_100f`, call `tcgen05.allocate` after `ACQBULK` and before `PREEXIT`:

```text
	ACQBULK  ->  tcgen05.allocate  ->  PREEXIT  ->  tcgen05.deallocate
```

Never call `tcgen05.allocate` before `ACQBULK`. Never emit `PREEXIT` before `tcgen05.allocate`. That order prevents TMEM deadlock between back-to-back `tcgen05` kernels on the same stream, including kernels launched by external libraries.

### Execute Release uniformly across all live warps

Every warp that stays alive in a CTA must execute `PREEXIT` on every live control-flow path. Never place `PREEXIT` inside `if (tid == 0)`, `if (lane == 0)`, or a single-warp branch while other warps stay in a loop. Warps that return early for out-of-bounds work satisfy the scheduler through `EXIT`.

### Call `nvptx.griddepcontrol` directly

Call `nvptx.griddepcontrol(.wait)` and `nvptx.griddepcontrol(.launch_dependents)` directly in kernel code. Do not add one-line wrapper functions around `nvptx.griddepcontrol`.

In multi-architecture files that also compile for `sm_80` or `sm_89`, gate both calls on `arch.has_pdl` from `zig/hw/base/arch.zig`:

```zig
	if (comptime arch.has_pdl) nvptx.griddepcontrol(.wait);
```

In files that compile only for `sm_90a`, `sm_100f`, or `sm_120f`, call `nvptx.griddepcontrol` without a guard.

### Match host launch flags to device support

Set `LaunchConfig.pdl = gen.resources().has_pdl` in every host selector that launches a PDL kernel. The flag `has_pdl` in `zig/host/select/types.zig` is `false` on `sm80`, `sm86`, and `sm89`, and `true` on `sm90`, `sm100`, and `sm120`.

Apply the same rule to secondary launches (`Amax`, `Reduce`, and composed launches) and tail launches (`tail_launch` and `sm120` square tail bands). Never set `LaunchConfig.pdl = true` on `sm80`, `sm86`, or `sm89`. Never set `LaunchConfig.pdl = true` on a kernel that omits `ACQBULK`.

## Allowed work in the Pre-wait prologue

The table below lists what a kernel can and cannot run before `ACQBULK`:

| Allowed before `ACQBULK` | Forbidden before `ACQBULK` |
| --- | --- |
| Grid, CTA, warp, lane, row, column, and chunk index math | Any `LDG`, `STG`, `REDG`, `ATOMG`, or `cp.async` instruction |
| Bounds checks and early returns for out-of-bounds threads | Any `tma.load`, `tma.loadPair`, `tma.loadMulticast`, `tma.store`, or `bulk.load` call |
| Pointer alignment checks and stride math | Any read of `B`, `weight_scales`, `bias`, `residual`, `w`, `rope`, or `scale[0]` |
| `nvptx.cache.createpolicy` calls | Any write to `out`, even in write-only kernels |
| `nvptx.cache.prefetchTensormap` calls on by-value `.param` maps | Any `tcgen05.allocate` call |
| Shared-memory `mbarrier.init`, `ring.init`, `fenceMbarrierInit`, `barrierSyncAligned`, and `cluster.sync` | |
| `cluster.setMaxRegisters` calls | |
| Pure register computation with zero memory access, such as Philox and Box-Muller in `randn` | |

## Kernel archetypes and handoff placement

Match each new or modified kernel to one of the seven archetypes below.

### Archetype A1, pure compute then store

Applies to `zig/kernels/elementwise/randn.zig`.

1. Compute thread indices, return if `base >= count`, and run the entire Philox and Box-Muller packing loop into register `words` in the Pre-wait prologue.
2. Emit `ACQBULK` and `PREEXIT` right before the aligned and tail stores to `out`:

```zig
	if (comptime arch.has_pdl) {
		nvptx.griddepcontrol(.wait);
		nvptx.griddepcontrol(.launch_dependents);
	}
```

3. Write `words` to `out` in the Post-release tail.

### Archetype A2, single-pass streaming

Applies to `axpby` (`zig/kernels/elementwise/axpby.zig`), `qk_rms_norm_rope` (`zig/kernels/norm/qk_rms_norm_rope.zig`), `BlockQuantizer` (`zig/kernels/quantize/quantize_fp8_swizzled.zig`), `QuantizeRows` and `QuantizeTensorwise` (`zig/kernels/quantize/quantize_fp8_linear.zig`), `BlockGlu` and `RowGlu` (`zig/kernels/activations/glu_quantize.zig`), `bf16Outputs` (`zig/kernels/activations/glu_bwd.zig`), and `Reduce` (`zig/kernels/gemm/gemm_decode_reduce.zig`).

1. Compute coordinates, out-of-bounds early returns, alignment flags, and cache policies in the Pre-wait prologue.
2. Emit `ACQBULK` before the first global load, including scalar loads such as `scale[0]` in `QuantizeTensorwise` and `partials` in `Reduce`.
3. Load inputs and run pointwise math or warp reductions in the Body.
4. Emit `PREEXIT` uniformly across all live warps right before the output store phase. Place `PREEXIT` before lane-divergent returns such as `if (!valid) return` in `QuantizeRows` or `if (plane == 2)` in `qk_rms_norm_rope`. For a short multi-wave streaming loop such as `axpby`, emit `PREEXIT` right after `ACQBULK`.
5. Issue streaming output and scale stores in the Post-release tail.

### Archetype A3, multi-pass and CTA-reduced streaming

Applies to `rms_norm` (`zig/kernels/norm/rms_norm.zig`), `TileQuantizer`, `RowQuantizer`, `HeldRowQuantizer`, and `ColumnQuantizer` (`zig/kernels/quantize/quantize_fp8_swizzled.zig`), `QuantizeTiles` (`zig/kernels/quantize/quantize_fp8_linear.zig`), `RowGluQuant` (`zig/kernels/activations/glu_quantize.zig`), and `operands` (`zig/kernels/activations/glu_bwd.zig`).

1. Compute tile, row, and column coordinates, alignment flags, and cache policies in the Pre-wait prologue.
2. Emit `ACQBULK` before any global load or padding-only global store. Some kernels have padding-only branches, such as `first_row >= rows` in `ColumnQuantizer` and `glu_bwd.operands`, or `tile_column * tile >= width` in `TileQuantizer`. Place `ACQBULK` before the branch and emit `PREEXIT` before the padding stores.
3. Load inputs and run warp and CTA reductions through the final `barrierSyncAligned` in the Body.
4. Emit `PREEXIT` uniformly right after the final reduction barrier.
5. Quantize or normalize and write codes and scales in the Post-release tail.

### Archetype B, persistent single-role kernels

Applies to `Amax` (`zig/kernels/quantize/quantize_fp8_linear.zig`), `gemm_bf16_sm80` (`zig/kernels/gemm/mma_sync/gemm_bf16_sm80.zig`), `gemm_fp8_sm89` (`zig/kernels/gemm/mma_sync/gemm_fp8_sm89.zig`), and `gemm_decode_sm89` (`zig/kernels/gemm/mma_sync/gemm_decode_sm89.zig`).

For `Amax`:

1. Compute `chunks`, `tid`, `step`, `i`, and `aligned32` in the Pre-wait prologue.
2. Emit `ACQBULK` and `PREEXIT` right before the grid-stride loop. `Amax` uses no dynamic shared memory and no TMEM, so an early release allows `QuantizeTensorwise` to occupy the first SM that exits `Amax`.

For persistent tiled GEMM kernels (`gemm_bf16_sm80`, `gemm_fp8_sm89`, and `DecodeContiguous` in `gemm_decode_sm89`):

1. Compute tile schedules, warp and lane coordinates, and shared-memory pointers in the Pre-wait prologue.
2. Emit `ACQBULK` before entering the tile loop or issuing the first global load or `cp.async`.
3. Emit `PREEXIT` once, uniformly across all warps, right before the epilogue store of the final tile owned by the CTA. For single-tile kernels (`FewRowsGemm`, `FewRowsMxfp8`, and `Decode`), emit `PREEXIT` right after the K-loop reduction barrier and before warp-0 epilogue returns.

### Archetype C, warp-specialized cluster WGMMA kernels

Applies to `gemm_fp8_sm90` (`zig/kernels/gemm/wgmma/gemm_fp8_sm90.zig`) and `gemm_decode_sm90` (`zig/kernels/gemm/wgmma/gemm_decode_sm90.zig`).

For `gemm_fp8_sm90`:

1. Compute `walk`, `tiles`, and `rank` in the Pre-wait prologue. Have `tid == 0` prefetch `a_map` and `b_map` with `nvptx.cache.prefetchTensormap` and initialize `ring`. Run `cluster.sync()`, then redistribute registers with `cluster.setMaxRegisters`.
2. Emit `ACQBULK` once in warp 0 before calling `produce`, and once at the top of `consume`.
3. Emit `PREEXIT` across all warps in the CTA:
	- In the producer warpgroup (`tid < 128`), have warp 0 run `nvptx.barWarpSync(.all)` after `produce` returns. Then have all four warps in `tid < 128` execute `PREEXIT` before the final `cluster.sync()`.
	- In consumer warpgroups (`tid >= 128`), execute `PREEXIT` once before the epilogue store of the final tile (`total_items - cluster_index <= walk.stride`). If the cluster has zero tiles, execute `PREEXIT` immediately.

For `gemm_decode_sm90`:

1. Prefetch `w_map` and `a_map`, initialize `ring`, and call `nvptx.barrierSyncAligned(.work_group, null)` in the Pre-wait prologue.
2. Emit `ACQBULK` and `PREEXIT` right after that barrier.

### Archetype D, warp-specialized `tcgen05` TMEM kernels

Applies to `gemm_fp8_sm100` (`zig/kernels/gemm/tcgen05/gemm_fp8_sm100.zig`) and `gemm_decode_sm100` (`zig/kernels/gemm/tcgen05/gemm_decode_sm100.zig`).

For `gemm_fp8_sm100`:

1. Compute `walk`, `layout`, and `rank` in the Pre-wait prologue. Have `warp == producer_warp` prefetch all active tensormaps (`maps.a`, `maps.b`, `y_map` when not QKV, `maps.a_scales`, `maps.b_scales`, and `maps.low` and `maps.up` when low-rank). Have `thread == 0` initialize all `Shared` mbarriers and call `nvptx.fenceMbarrierInit()`. Synchronize with `cluster.sync()`.
2. Emit `ACQBULK` across the CTA before `tcgen05.allocate`.
3. Have `warp == 0` run `tcgen05.allocate(.two, &Shared.tensor_base, columns)` and `tcgen05.relinquishAllocPermit(.two)`, followed by `tcgen05.fence(.before_thread_sync)`, `cluster.sync()`, and `tcgen05.fence(.after_thread_sync)`.
4. Emit `PREEXIT` across all six warps in both CTAs:
	- The producer warp (`warp == producer_warp`) emits `PREEXIT` right after `produce` returns.
	- The issue warp (`warp > producer_warp`) emits `PREEXIT` on both `rank == 0` and `rank == 1` after `issue` returns.
	- The epilogue warps (`warp < producer_warp`) emit `PREEXIT` in `drain` after waiting on `Shared.accumulator_full` for the final tile (`walk.count - tile_index <= walk.step`). If `walk.first >= walk.count`, they emit `PREEXIT` immediately.
5. Finish final output stores, run `cluster.sync()`, and deallocate TMEM with `tcgen05.deallocate(.two, tensor, columns)`.

For `gemm_decode_sm100`:

1. Initialize all mbarriers, call `nvptx.fenceMbarrierInit()`, and prefetch `maps.weight` and `maps.activation` in the Pre-wait prologue.
2. Emit `ACQBULK` across the CTA before `tcgen05.allocate`.
3. Allocate TMEM with `tcgen05.allocate(.one, &Shared.tensor_base, columns)`, relinquish the permit, fence, call `nvptx.barrierSyncAligned(.work_group, null)`, fence again, and emit `PREEXIT`.

### Archetype E, non-persistent warp-specialized GEMM and FlashAttention

Applies to `gemm_fp8_sm120` (`zig/kernels/gemm/sm120/gemm_fp8_sm120.zig`) and FlashAttention (`zig/kernels/exports/sm90/flash_fwd.zig`, `zig/kernels/exports/sm100/flash_fwd.zig`, `zig/attn/bwd_aux/preprocess.zig`, `zig/attn/bwd_aux/postprocess.zig`, `zig/configs/manifest.zig`, and `zig/host/launch/attn.zig`).

- In `gemm_fp8_sm120`, prefetch `map_a` and `map_b`, initialize `ring`, and call `nvptx.barrierSyncAligned(.work_group, null)`. Then emit `ACQBULK` and `PREEXIT` unconditionally for every variant (`store`, `low_rank`, `glu`, `qk_rms_norm_rope`, `split_k`, and square tail tiles).
- In `flash_fwd` on `sm_90a` and `sm_100f`, set `result.pdl = 1` in `zig/configs/manifest.zig` and call `nvptx.griddepcontrol(.wait)` unconditionally before `Forward.Kernel.run`. That order keeps `ACQBULK` ahead of TMEM allocation in `WarpSpecializedKernel` and overlaps dense attention with `qk_rms_norm_rope`.
- In `flash_bwd`, `preprocess` emits `ACQBULK` and `PREEXIT` before `clearGridChunks`. The main backward kernels keep their existing per-stage `ACQBULK` and `PREEXIT` calls. Both `postprocess` and `fix_dk` emit `ACQBULK` before reading `cu_seqlens_q` or `dk_states` and emit `PREEXIT` before writing outputs. Keep `LaunchConfig.pdl = false` on `flash_attn_bwd_clear` and `prepare_varlen_num_blocks` because neither kernel emits `ACQBULK`.

## Verification commands

Run these checks after any PDL change.

1. Run host unit tests to verify `LaunchConfig.pdl` parity across `sm80`, `sm86`, `sm89`, `sm90`, `sm100`, and `sm120` (`test "pdl host parity across all op selectors"` in `tests/host_tests.zig`):

```sh
	zig build test-host
```

2. Build all target architectures and `gpu_runner`:

```sh
	zig build all gpu-runner -Dsm=sm_89 -Dsm=sm_90a -Dsm=sm_100f -Dsm=sm_120f
```

3. Inspect SASS with `cuobjdump` for `ACQBULK` and `PREEXIT`:

```sh
	cuobjdump -arch sm_89 -sass zig-out/cubin/quantize_fp8_swizzled_sm89.cubin | rg 'ACQBULK|PREEXIT'
	cuobjdump -arch sm_100f -sass zig-out/cubin/gemm_fp8_sm100.cubin | rg 'Function :|ACQBULK|PREEXIT|LDL|STL'
```

Verify four properties across all compiled op cubins:

- On `sm_89`, `ACQBULK` count is 0 and `PREEXIT` count is 0.
- On `sm_90a`, `sm_100f`, and `sm_120f`, every PDL op kernel contains at least one `ACQBULK` and at least one `PREEXIT`.
- No `LDG`, `STG`, `REDG`, `ATOMG`, `LDGSTS`, `UTMALDG`, `UTMASTG`, or TMEM allocation appears before the first `ACQBULK` on the entry path.
- Stack spill count (`LDL` and `STL`) does not increase.

4. Run hardware correctness verification across every target architecture:

```sh
	LD_LIBRARY_PATH=zig-out/lib ./zig-out/bin/gpu_runner verify --cubins=zig-out/cubin --refs=zig-out/test-bundle/refs
```

5. Stress back-to-back CUDA-graph sequences on `sm_90a`, `sm_100f`, and `sm_120f` (including back-to-back `tcgen05` GEMMs on `sm_100f`) and compare output tensors bitwise against stream-synchronized runs.
