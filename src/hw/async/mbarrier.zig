const std = @import("std");
const nvptx = std.nvptx;
const hw_base = @import("hw_base");
const cluster = @import("cluster.zig");
const Mbarrier = nvptx.Mbarrier;
const elect = hw_base.elect;

pub const Order = enum { cta, cluster };

pub const Arrival = enum {
    thread,
    warp,
    warp_synced,
    cp_async,
    leader_cta,
    leader_release_cluster,
    peer_release_cluster,
};

pub const Scope = enum { cta, cluster, launch };

pub const Waiter = enum { initializer, other };

pub inline fn phaseParity(phase: u32) u32 {
    return phase & 1;
}

pub fn wait(comptime order: Order, barrier: *addrspace(.shared) Mbarrier, phase: u32) void {
    const parity = phaseParity(phase);
    if (comptime hw_base.arch.sm < 90) {
        comptime std.debug.assert(order == .cta);
        // Dispatch literal parity 0/1 so ptxas lowers `mbarrier.test_wait.parity` directly with
        // an immediate LOP3 mask instead of a runtime `IMAD` register, which ptxas can schedule
        // after the `EIATTR_INSTR_REG_MAP`-tagged `LDS` on sm_80/sm_89.
        if (parity == 0) {
            while (!barrier.testWaitPhase(0)) {}
        } else {
            while (!barrier.testWaitPhase(1)) {}
        }
        return;
    }
    switch (order) {
        .cta => while (!barrier.tryWaitPhase(parity, null, null)) {},
        .cluster => while (!barrier.tryWaitPhase(parity, .{
            .semantics = .acquire,
            .scope = .cluster,
        }, null)) {},
    }
}

pub fn waitSuspendHint(
    barrier: *addrspace(.shared) Mbarrier,
    phase: u32,
    comptime nanoseconds: u32,
) void {
    if (nanoseconds == 0) return wait(.cta, barrier, phase);
    while (!barrier.tryWaitPhase(phaseParity(phase), null, nanoseconds)) {}
}

pub fn waitBackoff(
    barrier: *addrspace(.shared) Mbarrier,
    phase: u32,
    comptime nanoseconds: u32,
) void {
    if (nanoseconds == 0) return wait(.cta, barrier, phase);
    while (!barrier.tryWaitParity(@truncate(phase))) nvptx.nanosleep(nanoseconds);
}

/// Fast-path non-blocking probe before reading `%globaltimer`; traps if `barrier` does not reach
/// `phase` within `timeout_ns` nanoseconds.
pub inline fn waitPhaseBounded(
    barrier: *addrspace(.shared) Mbarrier,
    phase: u32,
    comptime order: ?nvptx.mbarrier.WaitOrder,
    comptime timeout_ns: u64,
) void {
    const parity = phaseParity(phase);
    if (barrier.tryWaitPhase(parity, order, null)) return;
    const start = nvptx.globaltimer();
    while (!barrier.tryWaitPhase(parity, order, null)) {
        if (nvptx.globaltimer() -% start > timeout_ns) @trap();
    }
}

pub fn arrive(comptime arrival: Arrival, barrier: *addrspace(.shared) Mbarrier) void {
    switch (arrival) {
        .thread => _ = barrier.arrive(),
        .cp_async => nvptx.cp_async.mbarrierArriveNoinc(barrier),
        .warp, .warp_synced, .leader_cta, .leader_release_cluster, .peer_release_cluster => {
            // Synchronize all 32 lanes before the elected lane arrives so every lane's prior
            // shared-memory or TMEM accesses happen-before the arrival (PTX ISA 9.7.15.2,
            // 9.7.15.16.16).
            nvptx.barWarpSync(.all);
            if (elect.oneSync()) switch (arrival) {
                .warp, .warp_synced => _ = barrier.arrive(),
                // Cross-CTA arrivals to the leader CTA's mbarrier require cluster release scope
                // so prior operations on CTA 1 happen-before CTA 0's cluster-acquire wait
                // (PTX ISA 9.7.15.16.16).
                .leader_cta, .leader_release_cluster => nvptx.mbarrier.arriveCluster(
                    cluster.leaderAddress(barrier),
                    .{ .semantics = .release, .scope = .cluster },
                ),
                .peer_release_cluster => nvptx.mbarrier.arriveCluster(
                    cluster.peerAddress(barrier),
                    .{ .semantics = .release, .scope = .cluster },
                ),
                else => comptime unreachable,
            };
            nvptx.barWarpSync(.all);
        },
    }
}

pub fn arrivals(comptime arrival: Arrival, comptime warps: u32, ctas: u32) u32 {
    return switch (arrival) {
        .thread, .cp_async => 32 * warps,
        .warp, .warp_synced, .peer_release_cluster => warps,
        .leader_cta, .leader_release_cluster => ctas * warps,
    };
}

pub fn pipelineInitFence() void {
    if (hw_base.arch.sm < 90) return;
    nvptx.fenceMbarrierInit();
    nvptx.fenceProxyAsync(.shared);
}

pub fn pipelineInitArrive(comptime scope: Scope) void {
    switch (scope) {
        .cta => {},
        .cluster => nvptx.barrierClusterArrive(.relaxed, true),
        .launch => if (cluster.count() > 1) nvptx.barrierClusterArrive(.relaxed, true),
    }
}

pub fn pipelineInitWait(comptime scope: Scope, comptime thread_count: u32, waiter: Waiter) void {
    switch (scope) {
        .cta => waitCta(thread_count, waiter),
        .cluster => cluster.wait(),
        .launch => if (cluster.count() > 1) cluster.wait() else waitCta(thread_count, waiter),
    }
}

fn waitCta(comptime thread_count: u32, waiter: Waiter) void {
    switch (waiter) {
        .initializer => nvptx.barrierArriveAligned(.work_group, thread_count),
        .other => nvptx.barrierSyncAligned(.work_group, thread_count),
    }
}

pub fn PipelineState(comptime stages: u32) type {
    comptime std.debug.assert(stages >= 1);
    return struct {
        count: u32,

        const Barriers = *addrspace(.shared) [stages]Mbarrier;

        pub fn index(state: @This()) u32 {
            return if (stages == 1) 0 else state.count % stages;
        }

        pub fn phase(state: @This()) u32 {
            return if (stages == 1) state.count else state.count / stages;
        }

        pub fn consumerWait(state: @This(), full: Barriers) void {
            wait(.cta, &full[state.index()], state.phase());
        }

        pub fn consumerRelease(state: @This(), comptime arrival: Arrival, empty: Barriers) void {
            arrive(arrival, &empty[state.index()]);
        }
    };
}
