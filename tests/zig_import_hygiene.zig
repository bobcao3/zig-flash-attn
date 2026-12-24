const std = @import("std");

fn isAllowedTopDir(name: []const u8) bool {
    return std.mem.eql(u8, name, "attn") or
        std.mem.eql(u8, name, "configs") or
        std.mem.eql(u8, name, "hw") or
        std.mem.eql(u8, name, "kernels");
}

test "zig source tree layout and import hygiene" {
    const io = std.testing.io;
    const alloc = std.testing.allocator;

    var zig_dir = try std.Io.Dir.cwd().openDir(io, "zig", .{ .iterate = true });
    defer zig_dir.close(io);

    var top_iter = zig_dir.iterate();
    var top_count: usize = 0;
    while (try top_iter.next(io)) |entry| {
        try std.testing.expectEqual(std.Io.File.Kind.directory, entry.kind);
        if (!isAllowedTopDir(entry.name)) {
            std.debug.print("unexpected top-level entry under zig/: {s}\n", .{entry.name});
            return error.UnexpectedTopLevelEntry;
        }
        top_count += 1;
    }
    try std.testing.expectEqual(@as(usize, 4), top_count);

    var walker = try zig_dir.walk(alloc);
    defer walker.deinit(io);

    var zig_files: usize = 0;
    while (try walker.next(io)) |entry| {
        if (entry.kind != .file) continue;
        if (!std.mem.endsWith(u8, entry.basename, ".zig")) continue;
        zig_files += 1;

        const content = try entry.dir.readFileAlloc(
            io,
            entry.basename,
            alloc,
            .limited(4 * 1024 * 1024),
        );
        defer alloc.free(content);

        const is_export = std.mem.startsWith(u8, entry.path, "kernels/exports/");
        const is_profile = std.mem.eql(u8, entry.path, "attn/profile.zig");

        var lines = std.mem.splitScalar(u8, content, '\n');
        var line_no: usize = 0;
        while (lines.next()) |raw_line| {
            line_no += 1;
            const trimmed = std.mem.trimStart(u8, raw_line, " \t");
            if (std.mem.startsWith(u8, trimmed, "//")) continue;

            if (std.mem.indexOf(u8, raw_line, "@import(\"root\")") != null) {
                std.debug.print("zig/{s}:{d}: forbidden @import(\"root\") guard\n", .{ entry.path, line_no });
                return error.ForbiddenRootGuard;
            }
            if (std.mem.indexOf(u8, raw_line, "@import(\"config\")") != null) {
                std.debug.print("zig/{s}:{d}: legacy @import(\"config\")\n", .{ entry.path, line_no });
                return error.LegacyConfigImport;
            }
            if (!is_export and std.mem.indexOf(u8, raw_line, "@import(\"build_options\")") != null) {
                std.debug.print("zig/{s}:{d}: build_options outside kernels/exports/\n", .{ entry.path, line_no });
                return error.BuildOptionsLeak;
            }
            if (!is_export and !is_profile and std.mem.indexOf(u8, raw_line, "@export(") != null) {
                std.debug.print("zig/{s}:{d}: @export outside kernels/exports/\n", .{ entry.path, line_no });
                return error.ExportOutsideExportsDir;
            }
            if (std.mem.indexOf(u8, raw_line, "@import(") != null) {
                if (!std.mem.startsWith(u8, raw_line, "const ") and
                    !std.mem.startsWith(u8, raw_line, "pub const "))
                {
                    std.debug.print("zig/{s}:{d}: mid-body @import call\n", .{ entry.path, line_no });
                    return error.MidBodyImport;
                }
            }
        }
    }
    try std.testing.expect(zig_files >= 55);
}
