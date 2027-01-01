const std = @import("std");
const nvptx = std.nvptx;
const hw_base = @import("hw_base");
const cluster = @import("cluster.zig");
const mbarrier = @import("mbarrier.zig");
const tma = @import("tma.zig");

const thread = hw_base.thread;
const elect = hw_base.elect;

pub fn WarpSpecializedKernel(comptime Params: type, comptime Roles: type) type {
    return struct {
        comptime {
            var role_registers: u32 = 0;
            var next_warp: u32 = 0;
            for (Roles.roles) |role| {
                _, const warps, const registers = role;
                role_registers += warps * registers * 32;
                next_warp += warps;
            }
            std.debug.assert(role_registers <= Roles.max_registers * Roles.thread_count);
            std.debug.assert(next_warp == Roles.thread_count / 32);
            std.debug.assert(Roles.initializer_warp < next_warp);
            if (@hasDecl(Roles, "tmem_warps")) {
                std.debug.assert(Roles.tmem_warps >> (Roles.thread_count / 32) == 0);
                std.debug.assert((Roles.tmem_warps >> Roles.tmem_allocator_warp) & 1 == 1);
                std.debug.assert((Roles.tmem_warps >> Roles.initializer_warp) & 1 == 0);
            }
        }

        pub fn run(params: Params, args: Roles.Args) void {
            if (@hasDecl(Roles, "prepare")) Roles.prepare(params, args);
            Roles.initialize();
            if (comptime @hasDecl(Roles, "tmem_warps") and Roles.init_scope == .cta) {
                if (thread.warp() == Roles.tmem_allocator_warp) {
                    Roles.allocateTmem();
                    nvptx.tcgen05.fence(.before_thread_sync);
                }
            }
            mbarrier.pipelineInitArrive(Roles.init_scope);
            const initializes = thread.warp() == Roles.initializer_warp;
            if (initializes) {
                if (elect.oneSync()) tma.prefetchMaps(args);
                nvptx.barWarpSync(.all);
            }
            mbarrier.pipelineInitWait(
                Roles.init_scope,
                Roles.thread_count,
                if (initializes) .initializer else .other,
            );
            // `pipelineInitWait` establishes a CTA-wide `bar.sync` in both `.cta` (via `waitCta`)
            // and `.cluster`/clustered (via `cluster.wait()`) scopes, ordering `prepare()`'s
            // generic `.shared::cta` writes before role execution (PTX ISA 9.7.15.7). For
            // clustered `cta_group::2` kernels, run `allocateTmem()` only after the cluster init
            // barrier so both CTAs' compiler-reserved `__nv_reservedSMEM_tcgen05_partition`
            // mbarriers are initialized before `tcgen05.alloc.cta_group::2` accesses peer DSMEM
            // (PTX ISA 9.7.16.10.2), then synchronize the CTA before `after_thread_sync`.
            if (comptime @hasDecl(Roles, "tmem_warps") and Roles.init_scope != .cta) {
                if (thread.warp() == Roles.tmem_allocator_warp) {
                    Roles.allocateTmem();
                    nvptx.tcgen05.fence(.before_thread_sync);
                }
                nvptx.barrierSyncAligned(.work_group, null);
            }
            if (@hasDecl(Roles, "tmem_warps") and
                (Roles.tmem_warps >> @intCast(thread.warp())) & 1 != 0)
            {
                nvptx.tcgen05.fence(.after_thread_sync);
            }
            comptime var first_warp: u32 = 0;
            inline for (Roles.roles) |role| {
                const runRole, const warps, const registers = role;
                if (thread.warp() >= first_warp and thread.warp() < first_warp + warps) {
                    if (registers > Roles.max_registers) {
                        cluster.setMaxRegisters(.inc, registers);
                    } else if (registers < Roles.max_registers) {
                        cluster.setMaxRegisters(.dec, registers);
                    }
                    runRole(params, args);
                }
                first_warp += warps;
            }
        }
    };
}
