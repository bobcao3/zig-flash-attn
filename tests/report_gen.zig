//! CLI entrypoint for the cross-device benchmark aggregator and Platinum report compiler.
//!
//! Collects compile-time operator coverage metadata from `host.all_ops` and `cases_index`
//! and delegates all parsing, aggregation, freshness classification, and JSON/HTML emission
//! to `report_gen_core.zig`.

const std = @import("std");
const host = @import("host");
const cases = @import("cases_index");
const core = @import("report_gen_core.zig");

pub fn main(init: std.process.Init) !void {
    @setEvalBranchQuota(100_000);
    var coverage: [host.all_ops.len]core.OpCoverage = undefined;
    inline for (host.all_ops, 0..) |entry, oi| {
        const fam = comptime cases.familyForOp(entry.name);
        const op_cases = cases.casesForOp(entry.name);
        var bench_cnt: usize = 0;
        for (op_cases) |kc_item| {
            if (kc_item.benchmark) bench_cnt += 1;
        }
        coverage[oi] = .{
            .op = entry.name,
            .family = fam,
            .tests = op_cases.len,
            .benchmarks = bench_cnt,
        };
    }
    try core.runCli(init, &coverage);
}
