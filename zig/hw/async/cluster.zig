const std = @import("std");
const nvptx = std.nvptx;

pub const rank = nvptx.clusterCtarank;
pub const count = nvptx.clusterNctarank;
pub const electOne = nvptx.electSync;
pub const griddepcontrol = nvptx.griddepcontrol;
pub const ArriveSemantics = nvptx.ClusterArriveSemantics;
pub const CancelResponse = @Vector(4, u32);

const cluster_registers: nvptx.Requirement = .{
    .ptx = 78,
    .sm = .{ .base = 90 },
    .threads = .thread,
};

fn readRegister(comptime name: []const u8, comptime dimension: u2) u32 {
    nvptx.require(name, cluster_registers);
    if (dimension > 2) @compileError(name ++ " needs a dimension from 0 to 2");
    return asm ("mov.u32 %[d], %" ++ name ++ "." ++ "xyz"[dimension..][0..1] ++ ";"
        : [d] "=r" (-> u32),
    );
}

pub fn ctaid(comptime dimension: u2) u32 {
    return readRegister("cluster_ctaid", dimension);
}

pub fn nctaid(comptime dimension: u2) u32 {
    return readRegister("cluster_nctaid", dimension);
}

pub fn clusterid(comptime dimension: u2) u32 {
    return readRegister("clusterid", dimension);
}

pub fn nclusterid(comptime dimension: u2) u32 {
    return readRegister("nclusterid", dimension);
}

pub fn map(pointer: anytype, target: u32) u32 {
    const address: u32 = if (@TypeOf(pointer) == u32) pointer else @intCast(@intFromPtr(pointer));
    return nvptx.mapaSharedCluster(address, target);
}

pub fn rankIn2Cta() u32 {
    return rank() & 1;
}

pub fn leaderAddress(pointer: anytype) u32 {
    return map(pointer, rank() & ~@as(u32, 1));
}

pub fn arriveReleaseCluster(cluster_address: u32) void {
    nvptx.mbarrier.arriveCluster(cluster_address, .{ .semantics = .release, .scope = .cluster });
}

pub fn completeTxReleaseCluster(cluster_address: u32, bytes: u32) void {
    nvptx.fence(.acq_rel, .cluster);
    nvptx.mbarrier.completeTxCluster(cluster_address, bytes, .cluster);
}

pub fn arrive(comptime semantics: ?ArriveSemantics, comptime aligned: bool) void {
    nvptx.barrierClusterArrive(semantics, aligned);
}

pub fn waitAligned(comptime aligned: bool) void {
    nvptx.barrierClusterWait(true, aligned);
}

pub fn wait() void {
    nvptx.barrierClusterWait(false, true);
    nvptx.fenceProxyAsyncSyncRestrict(.acquire);
}

pub fn sync() void {
    nvptx.barrierClusterArrive(.release, true);
    nvptx.barrierClusterWait(true, true);
}

pub fn peerAddress(pointer: anytype) u32 {
    return map(pointer, rankIn2Cta() ^ 1);
}

pub fn setMaxRegisters(comptime direction: enum { inc, dec }, comptime registers: u32) void {
    nvptx.require("setmaxnreg", .{
        .ptx = 80,
        .sm = .{ .family = &.{ 90, 100, 103, 110, 120, 121 } },
        .threads = .warpgroup,
    });
    if (registers < 24 or registers > 256 or registers % 8 != 0) {
        @compileError(std.fmt.comptimePrint("setmaxnreg cannot set {d} registers", .{registers}));
    }
    asm volatile (std.fmt.comptimePrint(
            "setmaxnreg.{t}.sync.aligned.u32 {d};",
            .{ direction, registers },
        ) ::: .{ .memory = true });
}

pub fn tryCancel(
    response: *addrspace(.shared) @Vector(4, u32),
    barrier: *addrspace(.shared) nvptx.Mbarrier,
    comptime multicast: bool,
) void {
    asm volatile ("clusterlaunchcontrol.try_cancel.async.shared::cta" ++
            ".mbarrier::complete_tx::bytes" ++
            (if (multicast) ".multicast::cluster::all" else "") ++
            ".b128 [%[response]], [%[barrier]];"
        :
        : [response] "r" (response),
          [barrier] "r" (barrier),
        : .{ .memory = true });
}

pub fn firstCtaid(
    response: *addrspace(.shared) const @Vector(4, u32),
    comptime dimension: u32,
) u32 {
    return asm volatile ("{\n.reg .b128 response;\n.reg .pred canceled;\n.reg .b32 ctaid;\n" ++
            "ld.shared.b128 response, [%[address]];\n" ++
            "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 canceled, response;\n" ++
            "mov.b32 ctaid, -1;\n" ++
            "@canceled clusterlaunchcontrol.query_cancel.get_first_ctaid::" ++
            "xyz"[dimension..][0..1] ++ ".b32.b128 ctaid, response;\n" ++
            "mov.b32 %[ctaid], ctaid;\n}"
        : [ctaid] "=r" (-> u32),
        : [address] "r" (response),
        : .{ .memory = true });
}

pub fn canceledCtaid(
    response: *addrspace(.shared) const CancelResponse,
    comptime dimension: u2,
) u32 {
    return firstCtaid(response, dimension);
}

pub fn load(cluster_address: u32) @Vector(4, f32) {
    return asm volatile ("ld.shared::cluster.v4.f32 %[values], [%[address]];"
        : [values] "=f" (-> @Vector(4, f32)),
        : [address] "r" (cluster_address),
        : .{ .memory = true });
}

pub fn arriveExpectTx(cluster_address: u32, comptime bytes: u32) void {
    nvptx.mbarrier.arriveExpectTxCluster(cluster_address, bytes, null);
}
