//! `Kit.zig` TUI presentation, Platinum visualization plots, JSONL I/O,
//! Chrome trace export, and interactive fullscreen benchmark explorer.
//!
//! Uses `kit.tui.Tui` in `.main_screen_flicker_free` by default (preserving
//! terminal scrollback with automatic plain-text fallback when non-TTY or
//! `NO_COLOR=1`) and `.fullscreen` when `opts.fullscreen == true`.

const std = @import("std");
const kit = @import("kit");
const tui = kit.tui;
const ref_compare = @import("ref_compare.zig");
const sol_bench = @import("sol_bench.zig");
const bench_clock = @import("bench_clock.zig");
const ClockSummary = bench_clock.Summary;

pub const Rgb = [3]u8;

fn rgbHex(comptime code: u24) Rgb {
    return .{ @truncate(code >> 16), @truncate((code >> 8) & 0xff), @truncate(code & 0xff) };
}

/// Platinum design language palettes matching `Kit.zig/examples/trace_viewer.zig`.
pub const Palette = struct {
    canvas: Rgb,
    raised: Rgb,
    ink: Rgb,
    muted: Rgb,
    label: Rgb,
    line: Rgb,
    faint: Rgb,
    grid: Rgb,
    selected: Rgb,
    window: Rgb,
    density: Rgb,
    marker: Rgb,
    idle: Rgb,
    tones: []const Rgb,
    on_tone: Rgb,
    success: Rgb,
    warning: Rgb,
    failure: Rgb,

    pub const dark: Palette = .{
        .canvas = rgbHex(0x0c0c0e),
        .raised = rgbHex(0x25232c),
        .ink = rgbHex(0xf7f4e8),
        .muted = rgbHex(0xb5adba),
        .label = rgbHex(0xb5adba),
        .line = rgbHex(0x736c82),
        .faint = rgbHex(0x736c82),
        .grid = rgbHex(0x25232c),
        .selected = rgbHex(0xd2cbf0),
        .window = rgbHex(0x28272e),
        .density = rgbHex(0xb5adba),
        .marker = rgbHex(0xffd58a),
        .idle = rgbHex(0x3d3a47),
        .tones = &.{
            rgbHex(0xd2cbf0), rgbHex(0xffcf78), rgbHex(0xa2cfc7), rgbHex(0xadd1ad),
            rgbHex(0xf0c1d3), rgbHex(0xd4aacf), rgbHex(0xaca8d9), rgbHex(0xffdd9e),
            rgbHex(0xbce3da), rgbHex(0xa0c096), rgbHex(0xdfa1af), rgbHex(0xe9bde1),
        },
        .on_tone = rgbHex(0x0c0c0e),
        .success = rgbHex(0xadd1ad),
        .warning = rgbHex(0xffcf78),
        .failure = rgbHex(0xf09ea7),
    };

    pub const light: Palette = .{
        .canvas = rgbHex(0xf7f4e8),
        .raised = rgbHex(0xd8d2f2),
        .ink = rgbHex(0x0c1115),
        .muted = rgbHex(0x46515d),
        .label = rgbHex(0x514a86),
        .line = rgbHex(0x0c1115),
        .faint = rgbHex(0xcbc2ad),
        .grid = rgbHex(0xe7e1cf),
        .selected = rgbHex(0x514a86),
        .window = rgbHex(0xd8d2f2),
        .density = rgbHex(0x9189cc),
        .marker = rgbHex(0xb5681f),
        .idle = rgbHex(0xe2dccb),
        .tones = &.{
            rgbHex(0xd8d2f2), rgbHex(0xffd58a), rgbHex(0xc3dedd),
            rgbHex(0xc8dfce), rgbHex(0xf2c9d9), rgbHex(0xe6cfe3),
        },
        .on_tone = rgbHex(0x0c1115),
        .success = rgbHex(0x236b3e),
        .warning = rgbHex(0xb5681f),
        .failure = rgbHex(0xb4233c),
    };

    pub fn forMode(is_light: bool) *const Palette {
        return if (is_light) &light else &dark;
    }

    pub fn tone(self: *const Palette, idx: usize) Rgb {
        return self.tones[idx % self.tones.len];
    }
};

pub const TestCaseReport = struct {
    op_name: []const u8,
    family: []const u8,
    case_id: []const u8,
    shape_str: []const u8,
    tolerance: []const u8,
    max_diff_str: []const u8,
    passed: bool,
    skipped: bool,
    cached: bool,
    error_detail: ?[]const u8 = null,
    rerun_cmd: ?[]const u8 = null,
    heatmap: ?ref_compare.Heatmap2D = null,
};

pub const CubinHash = struct {
    name: []const u8,
    sha256: [64]u8,
};

pub const RunMeta = struct {
    schema_version: u32 = 2,
    git_rev: []const u8 = "",
    env: []const u8 = "local",
    timestamp_unix_s: i64 = 0,
    timing_backend: []const u8 = "event",
    l2_mode: []const u8 = "cold",
    cubin_hashes: []const CubinHash = &.{},
    sm_clock: ?ClockSummary = null,
};

pub const BenchCaseReport = struct {
    op_name: []const u8,
    family: []const u8,
    case_id: []const u8,
    dynamic_group: ?[]const u8 = null,
    shape_str: []const u8,
    dynamic_extent: u64 = 0,
    median_us: f64,
    p95_us: f64,
    trials_us: []const f64,
    sm_clock: ?ClockSummary = null,
    achieved_str: []const u8,
    achieved_tflops: f64,
    achieved_gbps: f64,
    arithmetic_intensity: f64,
    regime: sol_bench.RooflineRegime,
    pct_sol: f64,
    suspect: bool,
    flop_count: u64 = 0,
    read_bytes: u64 = 0,
    write_bytes: u64 = 0,
    compute_unit: []const u8 = "none",
    t_mem_us: f64 = 0.0,
    t_compute_us: f64 = 0.0,
    t_sol_us: f64 = 0.0,
    kernel_sum_us: ?f64 = null,
    kernel_count: u32 = 0,
    num_regs: i32 = 0,
    smem_bytes: i32 = 0,
    delta_pct: ?f64 = null,
};

pub const BaselineEntry = struct {
    case_id: []const u8,
    median_us: f64,
    achieved_tflops: f64 = 0.0,
    achieved_gbps: f64 = 0.0,
};

pub const ReportOptions = struct {
    light: bool = false,
    fullscreen: bool = false,
    jsonl_path: ?[]const u8 = null,
    compare_path: ?[]const u8 = null,
    save_png_dir: ?[]const u8 = null,
    trace_path: ?[]const u8 = null,
    run_meta: RunMeta = .{},
};

// ============================================================================
// Formatting helpers (sparklines, % SoL bars, ANSI SGR styling)
// ============================================================================

const spark_levels = [_][]const u8{ "▁", "▂", "▃", "▄", "▅", "▆", "▇", "█" };
const bar_partials = [_][]const u8{ " ", "▏", "▎", "▍", "▌", "▋", "▊", "▉", "█" };

fn styledText(arena: std.mem.Allocator, text: []const u8, style: tui.Style, enable_color: bool) ![]const u8 {
    if (!enable_color) return text;
    var sgr_buf: [96]u8 = undefined;
    const seq = style.sgr(&sgr_buf);
    if (seq.len == 0) return text;
    return std.fmt.allocPrint(arena, "{s}{s}\x1b[0m", .{ seq, text });
}

/// Formats up to `max_cols` 8-level Unicode sparkline blocks from `trials_us`.
pub fn formatSparkline(arena: std.mem.Allocator, trials_us: []const f64, max_cols: usize) ![]const u8 {
    if (trials_us.len == 0 or max_cols == 0) return "";
    var min_v: f64 = trials_us[0];
    var max_v: f64 = trials_us[0];
    for (trials_us[1..]) |v| {
        if (v < min_v) min_v = v;
        if (v > max_v) max_v = v;
    }
    const span = max_v - min_v;
    const cols = @min(trials_us.len, max_cols);
    var out: std.Io.Writer.Allocating = .init(arena);
    for (0..cols) |i| {
        const idx = if (cols == trials_us.len) i else (i * trials_us.len) / cols;
        const v = trials_us[idx];
        const level: usize = if (span <= 1e-12)
            3
        else blk: {
            const norm = std.math.clamp((v - min_v) / span, 0.0, 1.0);
            break :blk @intFromFloat(@min(7.0, @floor(norm * 7.999)));
        };
        try out.writer.writeAll(spark_levels[level]);
    }
    return out.written();
}

/// Custom `tui.Component` painting an 8-level trial jitter sparkline directly to a `Surface`.
pub const SparklineComponent = struct {
    trials_us: []const f64,
    color: Rgb,
    max_cols: u16 = 16,

    pub fn measure(_: *const SparklineComponent, _: u16) u32 {
        return 1;
    }

    pub fn naturalWidth(self: *const SparklineComponent, limit: u16) u16 {
        const n: u16 = @intCast(@min(self.trials_us.len, self.max_cols));
        return @min(@max(n, 1), limit);
    }

    pub fn paint(self: *const SparklineComponent, surface: *tui.Component.Surface) tui.layout.Error!void {
        if (self.trials_us.len == 0 or surface.width == 0 or surface.height == 0) return;
        var min_v: f64 = self.trials_us[0];
        var max_v: f64 = self.trials_us[0];
        for (self.trials_us[1..]) |v| {
            if (v < min_v) min_v = v;
            if (v > max_v) max_v = v;
        }
        const span = max_v - min_v;
        const cols: usize = @min(self.trials_us.len, @min(@as(usize, surface.width), @as(usize, self.max_cols)));
        const style: tui.Style = .{ .foreground = .{ .rgb = self.color } };
        for (0..cols) |i| {
            const idx = if (cols == self.trials_us.len) i else (i * self.trials_us.len) / cols;
            const v = self.trials_us[idx];
            const level: usize = if (span <= 1e-12)
                3
            else blk: {
                const norm = std.math.clamp((v - min_v) / span, 0.0, 1.0);
                break :blk @intFromFloat(@min(7.0, @floor(norm * 7.999)));
            };
            try surface.put(@intCast(i), 0, spark_levels[level], style);
        }
    }
};

fn formatSolBar(
    arena: std.mem.Allocator,
    pct_sol: f64,
    suspect: bool,
    pal: *const Palette,
    enable_color: bool,
) ![]const u8 {
    const cells: usize = 8;
    const clamped = std.math.clamp(pct_sol, 0.0, 100.0);
    const eighths: usize = @intFromFloat(@round((clamped / 100.0) * @as(f64, @floatFromInt(cells * 8))));
    const full = @min(eighths / 8, cells);
    const rem = if (full < cells) eighths % 8 else 0;

    var bar_w: std.Io.Writer.Allocating = .init(arena);
    for (0..full) |_| try bar_w.writer.writeAll("█");
    if (full < cells) {
        try bar_w.writer.writeAll(bar_partials[rem]);
        for (full + 1..cells) |_| try bar_w.writer.writeByte(' ');
    }

    const bar_color: Rgb = if (suspect)
        pal.warning
    else if (pct_sol >= 70.0)
        pal.success
    else if (pct_sol >= 40.0)
        pal.warning
    else
        pal.failure;

    const styled_bar = try styledText(arena, bar_w.written(), .{ .foreground = .{ .rgb = bar_color } }, enable_color);
    if (suspect) {
        const flag = try styledText(arena, " !suspect", .{ .foreground = .{ .rgb = pal.warning }, .bold = true }, enable_color);
        return std.fmt.allocPrint(arena, "{s} {d:5.1}%{s}", .{ styled_bar, pct_sol, flag });
    }
    return std.fmt.allocPrint(arena, "{s} {d:5.1}%", .{ styled_bar, pct_sol });
}

fn findBaseline(baselines: []const BaselineEntry, case_id: []const u8) ?BaselineEntry {
    for (baselines) |b| {
        if (std.mem.eql(u8, b.case_id, case_id)) return b;
    }
    return null;
}

fn effectiveDeltaPct(row: BenchCaseReport, baselines: []const BaselineEntry) ?f64 {
    if (row.delta_pct) |d| return d;
    if (findBaseline(baselines, row.case_id)) |b| {
        if (b.median_us > 0.0 and row.median_us > 0.0) {
            // Positive delta means speedup (faster than baseline); negative means regression.
            return ((b.median_us - row.median_us) / b.median_us) * 100.0;
        }
    }
    return null;
}

fn formatDeltaCell(
    arena: std.mem.Allocator,
    delta_opt: ?f64,
    pal: *const Palette,
    enable_color: bool,
) ![]const u8 {
    const d = delta_opt orelse return try styledText(arena, "-", .{ .foreground = .{ .rgb = pal.muted } }, enable_color);
    const raw = try std.fmt.allocPrint(arena, "{s}{d:.1}%", .{ if (d >= 0.0) "+" else "", d });
    const color: Rgb = if (d >= 2.0) pal.success else if (d <= -2.0) pal.failure else pal.muted;
    return styledText(arena, raw, .{ .foreground = .{ .rgb = color }, .bold = @abs(d) >= 5.0 }, enable_color);
}

// ============================================================================
// Self-contained RGB Plot Rasterizer + Crisp 5x7 Bitmap Font
// (3 bytes/pixel RGB matching `tui.Image.rgb` and `kit.media.png.writeFile`)
// ============================================================================

const Canvas = struct {
    width: u32,
    height: u32,
    rgb: []u8,

    fn init(gpa: std.mem.Allocator, width: u32, height: u32, bg: Rgb) !Canvas {
        const buf = try gpa.alloc(u8, @as(usize, width) * @as(usize, height) * 3);
        var i: usize = 0;
        while (i < buf.len) : (i += 3) {
            buf[i] = bg[0];
            buf[i + 1] = bg[1];
            buf[i + 2] = bg[2];
        }
        return .{ .width = width, .height = height, .rgb = buf };
    }

    fn deinit(self: *Canvas, gpa: std.mem.Allocator) void {
        gpa.free(self.rgb);
    }

    fn setPixel(self: *Canvas, x: i32, y: i32, color: Rgb) void {
        if (x < 0 or y < 0) return;
        const ux: u32 = @intCast(x);
        const uy: u32 = @intCast(y);
        if (ux >= self.width or uy >= self.height) return;
        const idx = (@as(usize, uy) * @as(usize, self.width) + @as(usize, ux)) * 3;
        self.rgb[idx] = color[0];
        self.rgb[idx + 1] = color[1];
        self.rgb[idx + 2] = color[2];
    }

    fn blendPixel(self: *Canvas, x: i32, y: i32, color: Rgb, alpha: u8) void {
        if (x < 0 or y < 0) return;
        const ux: u32 = @intCast(x);
        const uy: u32 = @intCast(y);
        if (ux >= self.width or uy >= self.height) return;
        const idx = (@as(usize, uy) * @as(usize, self.width) + @as(usize, ux)) * 3;
        const a: u16 = alpha;
        const inv: u16 = 255 - a;
        self.rgb[idx] = @intCast((@as(u16, color[0]) * a + @as(u16, self.rgb[idx]) * inv) / 255);
        self.rgb[idx + 1] = @intCast((@as(u16, color[1]) * a + @as(u16, self.rgb[idx + 1]) * inv) / 255);
        self.rgb[idx + 2] = @intCast((@as(u16, color[2]) * a + @as(u16, self.rgb[idx + 2]) * inv) / 255);
    }

    fn fillRect(self: *Canvas, x0: i32, y0: i32, w: i32, h: i32, color: Rgb) void {
        var y = y0;
        while (y < y0 + h) : (y += 1) {
            var x = x0;
            while (x < x0 + w) : (x += 1) {
                self.setPixel(x, y, color);
            }
        }
    }

    fn drawRect(self: *Canvas, x0: i32, y0: i32, w: i32, h: i32, color: Rgb) void {
        if (w <= 0 or h <= 0) return;
        self.drawLine(x0, y0, x0 + w - 1, y0, color, false);
        self.drawLine(x0, y0 + h - 1, x0 + w - 1, y0 + h - 1, color, false);
        self.drawLine(x0, y0, x0, y0 + h - 1, color, false);
        self.drawLine(x0 + w - 1, y0, x0 + w - 1, y0 + h - 1, color, false);
    }

    fn drawLine(self: *Canvas, x0_in: i32, y0_in: i32, x1: i32, y1: i32, color: Rgb, dashed: bool) void {
        var x0 = x0_in;
        var y0 = y0_in;
        const dx: i32 = @intCast(@abs(x1 - x0));
        const sx: i32 = if (x0 < x1) 1 else -1;
        const dy: i32 = -@as(i32, @intCast(@abs(y1 - y0)));
        const sy: i32 = if (y0 < y1) 1 else -1;
        var err = dx + dy;
        var step: u32 = 0;
        while (true) {
            if (!dashed or ((step / 4) % 2 == 0)) {
                self.setPixel(x0, y0, color);
            }
            if (x0 == x1 and y0 == y1) break;
            const e2 = 2 * err;
            if (e2 >= dy) {
                err += dy;
                x0 += sx;
            }
            if (e2 <= dx) {
                err += dx;
                y0 += sy;
            }
            step += 1;
        }
    }

    fn drawThickLine(self: *Canvas, x0: i32, y0: i32, x1: i32, y1: i32, color: Rgb, dashed: bool) void {
        self.drawLine(x0, y0, x1, y1, color, dashed);
        self.drawLine(x0, y0 + 1, x1, y1 + 1, color, dashed);
    }

    fn drawDisc(self: *Canvas, cx: i32, cy: i32, radius: i32, fill: Rgb, outline: Rgb) void {
        const r2 = radius * radius;
        const r_out = (radius + 1) * (radius + 1);
        var dy = -(radius + 1);
        while (dy <= radius + 1) : (dy += 1) {
            var dx = -(radius + 1);
            while (dx <= radius + 1) : (dx += 1) {
                const d2 = dx * dx + dy * dy;
                if (d2 <= r2) {
                    self.setPixel(cx + dx, cy + dy, fill);
                } else if (d2 <= r_out) {
                    self.setPixel(cx + dx, cy + dy, outline);
                }
            }
        }
    }

    fn drawSquareMarker(self: *Canvas, cx: i32, cy: i32, half: i32, fill: Rgb, outline: Rgb) void {
        self.fillRect(cx - half, cy - half, half * 2 + 1, half * 2 + 1, fill);
        self.drawRect(cx - half - 1, cy - half - 1, half * 2 + 3, half * 2 + 3, outline);
    }

    fn drawText(self: *Canvas, x0: i32, y0: i32, text: []const u8, color: Rgb) void {
        var x = x0;
        for (text) |ch| {
            const glyph = glyph5x7(ch);
            for (0..7) |row| {
                const bits = glyph[row];
                for (0..5) |col| {
                    if (((bits >> @intCast(4 - col)) & 1) != 0) {
                        self.setPixel(x + @as(i32, @intCast(col)), y0 + @as(i32, @intCast(row)), color);
                    }
                }
            }
            x += 6;
        }
    }
};

fn glyph5x7(raw_ch: u8) [7]u8 {
    const ch = std.ascii.toUpper(raw_ch);
    return switch (ch) {
        '0' => .{ 0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110 },
        '1' => .{ 0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110 },
        '2' => .{ 0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111 },
        '3' => .{ 0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110 },
        '4' => .{ 0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010 },
        '5' => .{ 0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110 },
        '6' => .{ 0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110 },
        '7' => .{ 0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000 },
        '8' => .{ 0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110 },
        '9' => .{ 0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100 },
        'A' => .{ 0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001 },
        'B' => .{ 0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110 },
        'C' => .{ 0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110 },
        'D' => .{ 0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100 },
        'E' => .{ 0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111 },
        'F' => .{ 0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000 },
        'G' => .{ 0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110 },
        'H' => .{ 0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001 },
        'I' => .{ 0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110 },
        'J' => .{ 0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100 },
        'K' => .{ 0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001 },
        'L' => .{ 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111 },
        'M' => .{ 0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001 },
        'N' => .{ 0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001 },
        'O' => .{ 0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110 },
        'P' => .{ 0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000 },
        'Q' => .{ 0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101 },
        'R' => .{ 0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001 },
        'S' => .{ 0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110 },
        'T' => .{ 0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100 },
        'U' => .{ 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110 },
        'V' => .{ 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100 },
        'W' => .{ 0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001 },
        'X' => .{ 0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001 },
        'Y' => .{ 0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100 },
        'Z' => .{ 0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111 },
        '.' => .{ 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100 },
        ',' => .{ 0b00000, 0b00000, 0b00000, 0b00000, 0b00100, 0b00100, 0b01000 },
        '-' => .{ 0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000 },
        '+' => .{ 0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000 },
        '_' => .{ 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b11111 },
        '/' => .{ 0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000 },
        ':' => .{ 0b00000, 0b01100, 0b01100, 0b00000, 0b01100, 0b01100, 0b00000 },
        '%' => .{ 0b11001, 0b11010, 0b00010, 0b00100, 0b01000, 0b01011, 0b10011 },
        '(' => .{ 0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010 },
        ')' => .{ 0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000 },
        '=' => .{ 0b00000, 0b00000, 0b11111, 0b00000, 0b11111, 0b00000, 0b00000 },
        '^' => .{ 0b00100, 0b01010, 0b10001, 0b00000, 0b00000, 0b00000, 0b00000 },
        '!' => .{ 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00000, 0b00100 },
        else => .{ 0, 0, 0, 0, 0, 0, 0 },
    };
}

fn lerpRgb(a: Rgb, b: Rgb, t_in: f32) Rgb {
    const t = std.math.clamp(t_in, 0.0, 1.0);
    return .{
        @intFromFloat(@as(f32, @floatFromInt(a[0])) * (1.0 - t) + @as(f32, @floatFromInt(b[0])) * t),
        @intFromFloat(@as(f32, @floatFromInt(a[1])) * (1.0 - t) + @as(f32, @floatFromInt(b[1])) * t),
        @intFromFloat(@as(f32, @floatFromInt(a[2])) * (1.0 - t) + @as(f32, @floatFromInt(b[2])) * t),
    };
}

fn heatmapColor(norm: f32, non_finite: bool, pal: *const Palette) Rgb {
    if (non_finite) return .{ 255, 64, 210 };
    const low = pal.raised;
    const mid = pal.selected;
    const warm = pal.marker;
    const hot = pal.failure;
    if (norm <= 0.33) return lerpRgb(low, mid, norm / 0.33);
    if (norm <= 0.66) return lerpRgb(mid, warm, (norm - 0.33) / 0.33);
    return lerpRgb(warm, hot, (norm - 0.66) / 0.34);
}

/// Renders a failure `Heatmap2D` into an RGB image (`256 x 128`) suitable for `tui.Image`.
pub fn renderHeatmapRgb(gpa: std.mem.Allocator, hm: ref_compare.Heatmap2D, pal: *const Palette) !struct { rgb: []u8, width: u32, height: u32 } {
    const width: u32 = 256;
    const height: u32 = 128;
    var canvas = try Canvas.init(gpa, width, height, pal.canvas);
    errdefer canvas.deinit(gpa);

    const pad_l: i32 = 8;
    const pad_t: i32 = 16;
    const pad_r: i32 = 8;
    const pad_b: i32 = 18;
    const plot_w: i32 = @as(i32, @intCast(width)) - pad_l - pad_r;
    const plot_h: i32 = @as(i32, @intCast(height)) - pad_t - pad_b;

    var title_buf: [64]u8 = undefined;
    const title = std.fmt.bufPrint(&title_buf, "ERROR HEATMAP  MAX={e:.3}", .{hm.max_val}) catch "ERROR HEATMAP";
    canvas.drawText(pad_l, 4, title, pal.ink);

    if (hm.width > 0 and hm.height > 0 and hm.values.len >= @as(usize, hm.width) * @as(usize, hm.height)) {
        const denom: f32 = if (hm.max_val > 0.0) hm.max_val else 1.0;
        var py: i32 = 0;
        while (py < plot_h) : (py += 1) {
            const hy: usize = @intCast(@divTrunc(py * @as(i32, @intCast(hm.height)), plot_h));
            var px: i32 = 0;
            while (px < plot_w) : (px += 1) {
                const hx: usize = @intCast(@divTrunc(px * @as(i32, @intCast(hm.width)), plot_w));
                const v = hm.values[hy * hm.width + hx];
                const non_fin = !std.math.isFinite(v) or v >= std.math.floatMax(f32) * 0.5;
                const norm = if (non_fin) 1.0 else std.math.clamp(v / denom, 0.0, 1.0);
                canvas.setPixel(pad_l + px, pad_t + py, heatmapColor(norm, non_fin, pal));
            }
        }
    }
    canvas.drawRect(pad_l - 1, pad_t - 1, plot_w + 2, plot_h + 2, pal.line);

    // Compact legend bar at bottom
    const bar_y = pad_t + plot_h + 6;
    const bar_w: i32 = 96;
    var bx: i32 = 0;
    while (bx < bar_w) : (bx += 1) {
        const t: f32 = @as(f32, @floatFromInt(bx)) / @as(f32, @floatFromInt(bar_w - 1));
        const col = heatmapColor(t, false, pal);
        canvas.fillRect(pad_l + 18 + bx, bar_y, 1, 6, col);
    }
    canvas.drawText(pad_l, bar_y, "0", pal.muted);
    canvas.drawText(pad_l + 18 + bar_w + 6, bar_y, "MAX", pal.muted);

    return .{ .rgb = canvas.rgb, .width = width, .height = height };
}

fn formatLogTick(buf: []u8, exp: i32) []const u8 {
    return switch (exp) {
        -2 => "0.01",
        -1 => "0.1",
        0 => "1",
        1 => "10",
        2 => "100",
        3 => "1K",
        4 => "10K",
        5 => "100K",
        else => std.fmt.bufPrint(buf, "1E{d}", .{exp}) catch "?",
    };
}

/// Renders a log-log Roofline plot (Arithmetic Intensity vs Achieved TFLOPS) against
/// device spec-sheet memory bandwidth slope and BF16 / FP8 Tensor Core ceilings.
pub fn renderRooflineRgb(
    gpa: std.mem.Allocator,
    sol: sol_bench.SolCalibration,
    rows: []const BenchCaseReport,
    pal: *const Palette,
) !struct { rgb: []u8, width: u32, height: u32 } {
    const width: u32 = 640;
    const height: u32 = 360;
    var canvas = try Canvas.init(gpa, width, height, pal.canvas);
    errdefer canvas.deinit(gpa);

    const pad_l: i32 = 58;
    const pad_r: i32 = 24;
    const pad_t: i32 = 34;
    const pad_b: i32 = 42;
    const plot_w: i32 = @as(i32, @intCast(width)) - pad_l - pad_r;
    const plot_h: i32 = @as(i32, @intCast(height)) - pad_t - pad_b;

    canvas.drawText(pad_l, 10, "ROOFLINE  (LOG10 AI FLOP/B  VS  ACHIEVED TFLOPS)", pal.ink);

    // Collect distinct families for consistent color assignment.
    var families: [32][]const u8 = undefined;
    var num_families: usize = 0;
    for (rows) |r| {
        var found = false;
        for (families[0..num_families]) |f| {
            if (std.mem.eql(u8, f, r.family)) {
                found = true;
                break;
            }
        }
        if (!found and num_families < families.len) {
            families[num_families] = r.family;
            num_families += 1;
        }
    }

    // Determine log10 axis bounds.
    var min_ai: f64 = 1.0;
    var max_ai: f64 = 1000.0;
    var min_tf: f64 = 0.1;
    var max_tf: f64 = @max(@max(sol.spec_bf16_tflops, sol.spec_fp8_tflops), 10.0) * 1.4;
    for (rows) |r| {
        if (r.arithmetic_intensity > 0.0 and r.achieved_tflops > 0.0) {
            min_ai = @min(min_ai, r.arithmetic_intensity * 0.5);
            max_ai = @max(max_ai, r.arithmetic_intensity * 2.0);
            min_tf = @min(min_tf, r.achieved_tflops * 0.5);
            max_tf = @max(max_tf, r.achieved_tflops * 1.5);
        }
    }
    const lx_min: f64 = @floor(std.math.log10(@max(min_ai, 0.05)));
    const lx_max: f64 = @ceil(std.math.log10(@max(max_ai, 10.0)));
    const ly_min: f64 = @floor(std.math.log10(@max(min_tf, 0.01)));
    const ly_max: f64 = @ceil(std.math.log10(@max(max_tf, 1.0)));
    const lx_span = @max(lx_max - lx_min, 1.0);
    const ly_span = @max(ly_max - ly_min, 1.0);

    const mapX = struct {
        fn call(val: f64, lmin: f64, span: f64, pl: i32, pw: i32) i32 {
            const lv = std.math.log10(@max(val, 1e-9));
            const t = std.math.clamp((lv - lmin) / span, 0.0, 1.0);
            return pl + @as(i32, @intFromFloat(@round(t * @as(f64, @floatFromInt(pw)))));
        }
    }.call;
    const mapY = struct {
        fn call(val: f64, lmin: f64, span: f64, pt: i32, ph: i32) i32 {
            const lv = std.math.log10(@max(val, 1e-9));
            const t = std.math.clamp((lv - lmin) / span, 0.0, 1.0);
            return pt + ph - @as(i32, @intFromFloat(@round(t * @as(f64, @floatFromInt(ph)))));
        }
    }.call;

    // Decade gridlines & tick labels
    var ex: i32 = @intFromFloat(lx_min);
    const ex_end: i32 = @intFromFloat(lx_max);
    while (ex <= ex_end) : (ex += 1) {
        const xv = std.math.pow(f64, 10.0, @floatFromInt(ex));
        const px = mapX(xv, lx_min, lx_span, pad_l, plot_w);
        canvas.drawLine(px, pad_t, px, pad_t + plot_h, pal.grid, false);
        var tb: [16]u8 = undefined;
        const lbl = formatLogTick(&tb, ex);
        canvas.drawText(px - @as(i32, @intCast(lbl.len * 3)), pad_t + plot_h + 6, lbl, pal.muted);
    }
    var ey: i32 = @intFromFloat(ly_min);
    const ey_end: i32 = @intFromFloat(ly_max);
    while (ey <= ey_end) : (ey += 1) {
        const yv = std.math.pow(f64, 10.0, @floatFromInt(ey));
        const py = mapY(yv, ly_min, ly_span, pad_t, plot_h);
        canvas.drawLine(pad_l, py, pad_l + plot_w, py, pal.grid, false);
        var tb: [16]u8 = undefined;
        const lbl = formatLogTick(&tb, ey);
        canvas.drawText(pad_l - @as(i32, @intCast(lbl.len * 6)) - 6, py - 3, lbl, pal.muted);
    }

    canvas.drawRect(pad_l, pad_t, plot_w, plot_h, pal.line);
    canvas.drawText(pad_l + @divTrunc(plot_w, 2) - 66, pad_t + plot_h + 22, "ARITHMETIC INTENSITY (FLOP/B)", pal.label);

    // Draw device spec-sheet ceilings (memory bandwidth slope + BF16 & FP8 horizontal roofs)
    const peak_tc = @max(sol.spec_bf16_tflops, sol.spec_fp8_tflops);
    const bw_tbps = sol.spec_bw_gbps * 1e-3;
    if (bw_tbps > 0.0 and peak_tc > 0.0) {
        const ai_lo = std.math.pow(f64, 10.0, lx_min);
        const ai_hi = std.math.pow(f64, 10.0, lx_max);
        const ridge = peak_tc / bw_tbps;
        const x_start = mapX(ai_lo, lx_min, lx_span, pad_l, plot_w);
        const y_start = mapY(@min(ai_lo * bw_tbps, peak_tc), ly_min, ly_span, pad_t, plot_h);
        const x_ridge = mapX(@min(ridge, ai_hi), lx_min, lx_span, pad_l, plot_w);
        const y_ridge = mapY(@min(@min(ridge, ai_hi) * bw_tbps, peak_tc), ly_min, ly_span, pad_t, plot_h);
        canvas.drawThickLine(x_start, y_start, x_ridge, y_ridge, pal.marker, false);
        var bw_lbl: [32]u8 = undefined;
        const txt = std.fmt.bufPrint(&bw_lbl, "SPEC BW {d:.0} GB/S", .{sol.spec_bw_gbps}) catch "SPEC BW";
        canvas.drawText(@min(x_start + 8, pad_l + plot_w - 110), @max(pad_t + 6, y_start - 14), txt, pal.marker);
    }

    if (sol.spec_bf16_tflops > 0.0) {
        const ridge_bf16 = if (bw_tbps > 0.0) sol.spec_bf16_tflops / bw_tbps else std.math.pow(f64, 10.0, lx_min);
        const x0 = mapX(ridge_bf16, lx_min, lx_span, pad_l, plot_w);
        const y0 = mapY(sol.spec_bf16_tflops, ly_min, ly_span, pad_t, plot_h);
        canvas.drawThickLine(x0, y0, pad_l + plot_w - 1, y0, pal.tone(0), false);
        var buf: [32]u8 = undefined;
        const txt = std.fmt.bufPrint(&buf, "SPEC BF16 {d:.0} TF", .{sol.spec_bf16_tflops}) catch "BF16";
        canvas.drawText(pad_l + plot_w - @as(i32, @intCast(txt.len * 6)) - 6, @max(pad_t + 4, y0 - 10), txt, pal.tone(0));
    }

    if (sol.spec_fp8_tflops > 0.0) {
        const ridge_fp8 = if (bw_tbps > 0.0) sol.spec_fp8_tflops / bw_tbps else std.math.pow(f64, 10.0, lx_min);
        const x0 = mapX(ridge_fp8, lx_min, lx_span, pad_l, plot_w);
        const y0 = mapY(sol.spec_fp8_tflops, ly_min, ly_span, pad_t, plot_h);
        canvas.drawThickLine(x0, y0, pad_l + plot_w - 1, y0, pal.tone(1), true);
        var buf: [32]u8 = undefined;
        const txt = std.fmt.bufPrint(&buf, "SPEC FP8 {d:.0} TF", .{sol.spec_fp8_tflops}) catch "FP8";
        canvas.drawText(pad_l + plot_w - @as(i32, @intCast(txt.len * 6)) - 6, @max(pad_t + 4, y0 - 10), txt, pal.tone(1));
    }

    // Plot measured data points colored by op family
    for (rows) |r| {
        if (r.arithmetic_intensity <= 0.0 or r.achieved_tflops <= 0.0) continue;
        var fam_idx: usize = 0;
        for (families[0..num_families], 0..) |f, i| {
            if (std.mem.eql(u8, f, r.family)) {
                fam_idx = i;
                break;
            }
        }
        const px = mapX(r.arithmetic_intensity, lx_min, lx_span, pad_l, plot_w);
        const py = mapY(r.achieved_tflops, ly_min, ly_span, pad_t, plot_h);
        canvas.drawDisc(px, py, 4, pal.tone(fam_idx), pal.on_tone);
    }

    // Compact legend in upper-left inside plot
    const max_leg = @min(num_families, 6);
    for (0..max_leg) |i| {
        const ly = pad_t + 8 + @as(i32, @intCast(i * 12));
        canvas.drawDisc(pad_l + 10, ly + 3, 3, pal.tone(i), pal.on_tone);
        canvas.drawText(pad_l + 18, ly, families[i], pal.ink);
    }

    return .{ .rgb = canvas.rgb, .width = width, .height = height };
}

/// Renders a dynamic scaling curve for one `.dynamic_group`, overlaying matched
/// `--compare` baseline entries on the exact same axes.
pub fn renderScalingRgb(
    gpa: std.mem.Allocator,
    group_name: []const u8,
    group_rows: []const BenchCaseReport,
    baselines: []const BaselineEntry,
    pal: *const Palette,
) !struct { rgb: []u8, width: u32, height: u32 } {
    const width: u32 = 640;
    const height: u32 = 300;
    var canvas = try Canvas.init(gpa, width, height, pal.canvas);
    errdefer canvas.deinit(gpa);

    const pad_l: i32 = 62;
    const pad_r: i32 = 24;
    const pad_t: i32 = 34;
    const pad_b: i32 = 40;
    const plot_w: i32 = @as(i32, @intCast(width)) - pad_l - pad_r;
    const plot_h: i32 = @as(i32, @intCast(height)) - pad_t - pad_b;

    const Point = struct {
        x: f64,
        y: f64,
        base_y: ?f64,
    };
    const pts = try gpa.alloc(Point, group_rows.len);
    defer gpa.free(pts);

    var use_tflops = false;
    var use_gbps = false;
    for (group_rows) |r| {
        if (r.achieved_tflops > 0.0) use_tflops = true;
        if (r.achieved_gbps > 0.0) use_gbps = true;
    }
    const y_unit: []const u8 = if (use_tflops) "TFLOPS" else if (use_gbps) "GB/S" else "US";

    var has_baseline = false;
    for (group_rows, 0..) |r, idx| {
        const xv: f64 = if (r.dynamic_extent > 0) @floatFromInt(r.dynamic_extent) else @floatFromInt(idx + 1);
        const yv: f64 = if (use_tflops) r.achieved_tflops else if (use_gbps) r.achieved_gbps else r.median_us;
        var base_y: ?f64 = null;
        if (findBaseline(baselines, r.case_id)) |b| {
            const by = if (use_tflops)
                (if (b.achieved_tflops > 0.0) b.achieved_tflops else if (b.median_us > 0.0) yv * (r.median_us / b.median_us) else 0.0)
            else if (use_gbps)
                (if (b.achieved_gbps > 0.0) b.achieved_gbps else if (b.median_us > 0.0) yv * (r.median_us / b.median_us) else 0.0)
            else
                b.median_us;
            if (by > 0.0) {
                base_y = by;
                has_baseline = true;
            }
        }
        pts[idx] = .{ .x = xv, .y = yv, .base_y = base_y };
    }

    std.mem.sort(Point, pts, {}, struct {
        fn lt(_: void, a: Point, b: Point) bool {
            return a.x < b.x;
        }
    }.lt);

    var title_buf: [96]u8 = undefined;
    const title = std.fmt.bufPrint(&title_buf, "SCALING: {s}  ({s})", .{ group_name, y_unit }) catch "SCALING";
    canvas.drawText(pad_l, 10, title, pal.ink);

    const x_min: f64 = pts[0].x;
    var x_max: f64 = pts[pts.len - 1].x;
    if (x_max <= x_min) x_max = x_min + 1.0;

    var y_max: f64 = 1e-6;
    for (pts) |p| {
        y_max = @max(y_max, p.y);
        if (p.base_y) |by| y_max = @max(y_max, by);
    }
    y_max *= 1.15;

    // Horizontal gridlines (4 divisions)
    for (0..5) |i| {
        const frac = @as(f64, @floatFromInt(i)) / 4.0;
        const py = pad_t + plot_h - @as(i32, @intFromFloat(@round(frac * @as(f64, @floatFromInt(plot_h)))));
        canvas.drawLine(pad_l, py, pad_l + plot_w, py, pal.grid, false);
        var lbl_buf: [20]u8 = undefined;
        const val = frac * y_max;
        const lbl = std.fmt.bufPrint(&lbl_buf, "{d:.1}", .{val}) catch "";
        canvas.drawText(pad_l - @as(i32, @intCast(lbl.len * 6)) - 6, py - 3, lbl, pal.muted);
    }

    canvas.drawRect(pad_l, pad_t, plot_w, plot_h, pal.line);

    const pxOf = struct {
        fn call(x: f64, xmin: f64, xmax: f64, pl: i32, pw: i32) i32 {
            const t = std.math.clamp((x - xmin) / (xmax - xmin), 0.0, 1.0);
            return pl + @as(i32, @intFromFloat(@round(t * @as(f64, @floatFromInt(pw)))));
        }
    }.call;
    const pyOf = struct {
        fn call(y: f64, ymax: f64, pt: i32, ph: i32) i32 {
            const t = std.math.clamp(y / ymax, 0.0, 1.0);
            return pt + ph - @as(i32, @intFromFloat(@round(t * @as(f64, @floatFromInt(ph)))));
        }
    }.call;

    // Baseline overlay (dashed)
    if (has_baseline) {
        var prev_bx: ?i32 = null;
        var prev_by: ?i32 = null;
        for (pts) |p| {
            const by = p.base_y orelse continue;
            const bx = pxOf(p.x, x_min, x_max, pad_l, plot_w);
            const py = pyOf(by, y_max, pad_t, plot_h);
            if (prev_bx) |px0| {
                canvas.drawThickLine(px0, prev_by.?, bx, py, pal.marker, true);
            }
            canvas.drawSquareMarker(bx, py, 3, pal.marker, pal.on_tone);
            prev_bx = bx;
            prev_by = py;
        }
    }

    // Current measured curve (solid)
    for (pts, 0..) |p, i| {
        const px = pxOf(p.x, x_min, x_max, pad_l, plot_w);
        const py = pyOf(p.y, y_max, pad_t, plot_h);
        if (i > 0) {
            const prev_px = pxOf(pts[i - 1].x, x_min, x_max, pad_l, plot_w);
            const prev_py = pyOf(pts[i - 1].y, y_max, pad_t, plot_h);
            canvas.drawThickLine(prev_px, prev_py, px, py, pal.selected, false);
        }
        canvas.drawDisc(px, py, 4, pal.selected, pal.on_tone);
        // X-axis tick label (skip overlapping labels if many points)
        if (pts.len <= 8 or i == 0 or i + 1 == pts.len or (i % 2 == 0)) {
            var xb: [20]u8 = undefined;
            const xl = std.fmt.bufPrint(&xb, "{d:.0}", .{p.x}) catch "";
            canvas.drawText(px - @as(i32, @intCast(xl.len * 3)), pad_t + plot_h + 6, xl, pal.muted);
        }
    }

    // Legend
    canvas.drawDisc(pad_l + 10, pad_t + 11, 3, pal.selected, pal.on_tone);
    canvas.drawText(pad_l + 18, pad_t + 8, "CURRENT", pal.ink);
    if (has_baseline) {
        canvas.drawSquareMarker(pad_l + 82, pad_t + 11, 3, pal.marker, pal.on_tone);
        canvas.drawText(pad_l + 90, pad_t + 8, "BASELINE", pal.marker);
    }

    return .{ .rgb = canvas.rgb, .width = width, .height = height };
}

fn savePlotPng(
    gpa: std.mem.Allocator,
    io: std.Io,
    dir_path: []const u8,
    filename: []const u8,
    rgb: []const u8,
    width: u32,
    height: u32,
) !void {
    try std.Io.Dir.cwd().createDirPath(io, dir_path);
    const full_path = try std.fs.path.join(gpa, &.{ dir_path, filename });
    defer gpa.free(full_path);
    try kit.media.png.writeFile(io, gpa, full_path, rgb, width, height);
}

fn sanitizeFilename(arena: std.mem.Allocator, name: []const u8) ![]const u8 {
    const out = try arena.alloc(u8, name.len);
    for (name, 0..) |c, i| {
        out[i] = if (std.ascii.isAlphanumeric(c) or c == '_' or c == '-') c else '_';
    }
    return out;
}

// ============================================================================
// 1. Test Summary Report (`zig build test`)
// ============================================================================

pub fn renderTestSummary(
    gpa: std.mem.Allocator,
    io: std.Io,
    env_map: ?*const std.process.Environ.Map,
    cases: []const TestCaseReport,
    opts: ReportOptions,
) !void {
    const pal = Palette.forMode(opts.light);
    var any_heatmap = false;
    for (cases) |c| {
        if (!c.skipped and !c.passed and c.heatmap != null) {
            any_heatmap = true;
            break;
        }
    }
    var session: tui.Tui = try .init(gpa, io, .{
        .pool = null,
        .mode = .main_screen_flicker_free,
        .input = false,
        .images = if (any_heatmap) .automatic else .none,
        .light_background = opts.light,
        .environment = env_map,
        .output = .stdout(),
        .input_file = .stdin(),
    });
    defer session.deinit();

    const cols = [_]tui.Column{
        .{ .title = "case", .alignment = .left },
        .{ .title = "shape", .alignment = .left },
        .{ .title = "tolerance", .alignment = .left },
        .{ .title = "max diff", .alignment = .right },
        .{ .title = "status", .alignment = .left },
        .{ .title = "cache", .alignment = .left },
    };

    // Preserve family encounter order
    var families: std.ArrayList([]const u8) = .empty;
    defer families.deinit(gpa);
    for (cases) |c| {
        var exists = false;
        for (families.items) |f| {
            if (std.mem.eql(u8, f, c.family)) {
                exists = true;
                break;
            }
        }
        if (!exists) try families.append(gpa, c.family);
    }

    var img_id: u32 = 1;
    for (families.items) |fam| {
        var row_arena = std.heap.ArenaAllocator.init(gpa);
        defer row_arena.deinit();
        const a = row_arena.allocator();

        var fam_rows: std.ArrayList([]const []const u8) = .empty;
        for (cases) |c| {
            if (!std.mem.eql(u8, c.family, fam)) continue;
            const status_cell = if (c.skipped)
                try styledText(a, "SKIP", .{ .foreground = .{ .rgb = pal.muted } }, session.color)
            else if (c.passed)
                try styledText(a, "PASS", .{ .foreground = .{ .rgb = pal.success }, .bold = true }, session.color)
            else
                try styledText(a, "FAIL", .{ .foreground = .{ .rgb = pal.failure }, .bold = true }, session.color);

            const cache_cell = if (c.cached)
                try styledText(a, "cached", .{ .foreground = .{ .rgb = pal.muted } }, session.color)
            else
                try styledText(a, "ran", .{ .foreground = .{ .rgb = pal.selected } }, session.color);

            const cells = try a.dupe([]const u8, &.{
                c.case_id,
                c.shape_str,
                c.tolerance,
                c.max_diff_str,
                status_cell,
                cache_cell,
            });
            try fam_rows.append(a, cells);
        }

        const header_line = try std.fmt.allocPrint(a, "{s}", .{fam});
        try session.append(.{ .text = .{
            .bytes = header_line,
            .style = .{ .foreground = .{ .rgb = pal.selected }, .bold = true },
        } });
        try session.append(.{ .table = .{
            .columns = &cols,
            .rows = fam_rows.items,
            .header = true,
            .rules = .none,
        } });
        try session.append(.{ .spacer = 1 });
    }

    // Failure diagnostics + compact spatial error heatmaps
    var passed_n: usize = 0;
    var failed_n: usize = 0;
    var skipped_n: usize = 0;
    var cached_n: usize = 0;

    for (cases) |c| {
        if (c.cached) cached_n += 1;
        if (c.skipped) {
            skipped_n += 1;
            continue;
        }
        if (c.passed) {
            passed_n += 1;
            continue;
        }
        failed_n += 1;

        var diag_arena = std.heap.ArenaAllocator.init(gpa);
        defer diag_arena.deinit();
        const a = diag_arena.allocator();

        var children: std.ArrayList(tui.Node) = .empty;
        const heading = try std.fmt.allocPrint(a, "{s} / {s} ({s})", .{ c.op_name, c.case_id, c.shape_str });
        try children.append(a, .{ .text = .{
            .bytes = heading,
            .style = .{ .foreground = .{ .rgb = pal.failure }, .bold = true },
        } });
        if (c.error_detail) |detail| {
            try children.append(a, .{ .text = .{
                .bytes = detail,
                .style = .{ .foreground = .{ .rgb = pal.ink } },
            } });
        }
        if (c.rerun_cmd) |cmd| {
            const line = try std.fmt.allocPrint(a, "rerun: {s}", .{cmd});
            try children.append(a, .{ .text = .{
                .bytes = line,
                .style = .{ .foreground = .{ .rgb = pal.marker } },
            } });
        }

        try session.append(.{ .box = .{
            .children = children.items,
            .border = .single,
            .title = "FAIL",
            .border_color = .{ .rgb = pal.failure },
            .padding = .{ .left = 1, .right = 1 },
        } });

        if (c.heatmap) |hm| {
            const rendered = try renderHeatmapRgb(gpa, hm, pal);
            defer gpa.free(rendered.rgb);
            try session.append(.{ .image = .{
                .rgb = rendered.rgb,
                .width = rendered.width,
                .height = rendered.height,
                .columns = 48,
                .rows = 12,
                .id = img_id,
                .alt = "[error heatmap unavailable in plain mode]",
            } });
            img_id += 1;
        }
        try session.append(.{ .spacer = 1 });
    }

    var sum_buf: [256]u8 = undefined;
    const summary = std.fmt.bufPrint(
        &sum_buf,
        "{d} finished · {d} passed · {d} failed · {d} skipped · {d} cached",
        .{ cases.len, passed_n, failed_n, skipped_n, cached_n },
    ) catch "finished";
    try session.append(.{ .text = .{
        .bytes = summary,
        .style = .{
            .foreground = .{ .rgb = if (failed_n == 0) pal.success else pal.failure },
            .bold = true,
        },
    } });

    try session.finish();
}

// ============================================================================
// 2. Live Benchmark Progress Bar (`BenchProgress`)
// ============================================================================

pub const BenchProgress = struct {
    session: tui.Tui,
    total: u64,
    light: bool,
    finished: bool = false,

    pub fn init(
        gpa: std.mem.Allocator,
        io: std.Io,
        env_map: ?*const std.process.Environ.Map,
        total: u64,
        light: bool,
    ) !BenchProgress {
        const session = try tui.Tui.init(gpa, io, .{
            .pool = null,
            .mode = .main_screen_flicker_free,
            .input = false,
            .images = .none,
            .progress = true,
            .light_background = light,
            .environment = env_map,
            .output = .stdout(),
            .input_file = .stdin(),
        });
        return .{
            .session = session,
            .total = total,
            .light = light,
        };
    }

    pub fn update(self: *BenchProgress, done: u64, current_label: []const u8) !void {
        if (self.finished) return;
        const pal = Palette.forMode(self.light);
        const pct: u64 = if (self.total == 0) 100 else @min(done, self.total) * 100 / self.total;
        var after_buf: [64]u8 = undefined;
        const after = std.fmt.bufPrint(&after_buf, "{d}/{d} ({d}%)", .{ done, self.total, pct }) catch "";
        try self.session.present(.{ .gauge = .{
            .done = done,
            .total = @max(self.total, 1),
            .label = current_label,
            .after = after,
            .color = .{ .rgb = pal.selected },
        } }, .{});
        try self.session.progress(done, self.total);
    }

    pub fn finish(self: *BenchProgress) !void {
        if (self.finished) return;
        self.finished = true;
        self.session.progress(self.total, self.total) catch {};
        try self.session.finish();
    }

    pub fn deinit(self: *BenchProgress) void {
        self.session.deinit();
    }
};

// ============================================================================
// 3. Benchmark Report (`zig build bench`, Scrollback + Plots + Fullscreen)
// ============================================================================

fn formatClockHeader(
    a: std.mem.Allocator,
    clock: ClockSummary,
    rows: []const BenchCaseReport,
) ![]const u8 {
    var thr_buf: [64]u8 = undefined;
    const thr_tags = bench_clock.formatThrottleReasons(&thr_buf, clock.throttle_reasons orelse 0);
    const flagged = clock.drifted or thr_tags.len > 0;
    var drifted_cases: usize = 0;
    var throttled_cases: usize = 0;
    for (rows) |r| {
        const c = r.sm_clock orelse continue;
        if (c.drifted) drifted_cases += 1;
        if (c.throttled()) throttled_cases += 1;
    }
    var aw: std.Io.Writer.Allocating = .init(a);
    const w = &aw.writer;
    if (flagged) try w.writeAll("! ");
    try w.print("SM clock {d}–{d} MHz (med {d:.0}) · {d:.1}% drift", .{
        clock.min_mhz,
        clock.max_mhz,
        clock.median_mhz,
        clock.drift_pct,
    });
    if (clock.baseline_mhz) |base| {
        try w.print(" · base {d} MHz", .{base});
    }
    if (drifted_cases > 0) {
        try w.print(" · {d}/{d} drifted", .{ drifted_cases, rows.len });
    }
    if (thr_tags.len > 0) {
        if (throttled_cases > 0) {
            try w.print(" · {d}/{d} thr[{s}]", .{ throttled_cases, rows.len, thr_tags });
        } else {
            try w.print(" · thr[{s}]", .{thr_tags});
        }
    }
    return aw.written();
}

fn formatCaseLabel(a: std.mem.Allocator, row: BenchCaseReport) ![]const u8 {
    const clock = row.sm_clock orelse return row.case_id;
    var thr_buf: [64]u8 = undefined;
    const thr_tags = bench_clock.formatThrottleReasons(&thr_buf, clock.throttle_reasons orelse 0);
    if (clock.drifted and thr_tags.len > 0) {
        return std.fmt.allocPrint(a, "!SM {d:.1}%,THR[{s}]  {s}", .{ clock.drift_pct, thr_tags, row.case_id });
    }
    if (clock.drifted) {
        return std.fmt.allocPrint(a, "!SM {d:.1}%  {s}", .{ clock.drift_pct, row.case_id });
    }
    if (thr_tags.len > 0) {
        return std.fmt.allocPrint(a, "!THR[{s}]  {s}", .{ thr_tags, row.case_id });
    }
    return row.case_id;
}

pub fn renderBenchReport(
    gpa: std.mem.Allocator,
    io: std.Io,
    env_map: ?*const std.process.Environ.Map,
    sol: sol_bench.SolCalibration,
    rows: []const BenchCaseReport,
    baselines: []const BaselineEntry,
    opts: ReportOptions,
) !void {
    if (opts.jsonl_path) |p| try writeBenchJsonlWithMeta(io, p, opts.run_meta, sol, rows);
    if (opts.trace_path) |p| try writeChromeTrace(gpa, io, p, rows);

    const pal = Palette.forMode(opts.light);

    if (opts.fullscreen) {
        try runFullscreenExplorer(gpa, io, env_map, sol, rows, baselines, opts, pal);
        return;
    }

    var session: tui.Tui = try .init(gpa, io, .{
        .pool = null,
        .mode = .main_screen_flicker_free,
        .input = false,
        .images = .automatic,
        .light_background = opts.light,
        .environment = env_map,
        .output = .stdout(),
        .input_file = .stdin(),
    });
    defer session.deinit();

    // Device, spec-sheet SoL, and informational microbenchmark header
    {
        var hdr_arena = std.heap.ArenaAllocator.init(gpa);
        defer hdr_arena.deinit();
        const a = hdr_arena.allocator();

        const dev_name = if (sol.deviceName().len > 0) sol.deviceName() else "CUDA Device";
        const spec_lbl = if (sol.specLabel().len > 0) sol.specLabel() else sol.sol_source.label();
        const l2_mb: f64 = @as(f64, @floatFromInt(sol.l2_cache_bytes)) / (1024.0 * 1024.0);
        const drv_major = @divTrunc(sol.driver_version, 1000);
        const drv_minor = @divTrunc(@mod(sol.driver_version, 1000), 10);

        const dev_line = try std.fmt.allocPrint(
            a,
            "{s} · sm_{d} · {d} SMs · {d:.0} MiB L2 · CUDA {d}.{d} · timing {s} ({s} L2)",
            .{ dev_name, sol.sm_arch, sol.sm_count, l2_mb, drv_major, drv_minor, opts.run_meta.timing_backend, opts.run_meta.l2_mode },
        );
        const has_split_fp8 = sol.spec_fp8_fast_accum_tflops > 0.0 and
            @abs(sol.spec_fp8_fast_accum_tflops - sol.spec_fp8_tflops) > 0.5;
        const sol_line = if (has_split_fp8)
            try std.fmt.allocPrint(
                a,
                "Spec SoL ({s}: {s}): mem {d:.1} GB/s · bf16 {d:.1} TFLOPS · fp8 {d:.1} TFLOPS (f16-acc {d:.1})",
                .{
                    sol.sol_source.label(),
                    spec_lbl,
                    sol.spec_bw_gbps,
                    sol.spec_bf16_tflops,
                    sol.spec_fp8_tflops,
                    sol.spec_fp8_fast_accum_tflops,
                },
            )
        else
            try std.fmt.allocPrint(
                a,
                "Spec SoL ({s}: {s}): mem {d:.1} GB/s · bf16 {d:.1} TFLOPS · fp8 {d:.1} TFLOPS",
                .{
                    sol.sol_source.label(),
                    spec_lbl,
                    sol.spec_bw_gbps,
                    sol.spec_bf16_tflops,
                    sol.spec_fp8_tflops,
                },
            );
        try session.append(.{ .text = .{
            .bytes = dev_line,
            .style = .{ .foreground = .{ .rgb = pal.ink }, .bold = true },
        } });
        if (opts.run_meta.sm_clock) |clock| {
            try session.append(.{ .text = .{
                .bytes = try formatClockHeader(a, clock, rows),
                .style = .{ .foreground = .{ .rgb = if (clock.drifted or clock.throttled()) pal.warning else pal.muted } },
            } });
        }
        try session.append(.{ .text = .{
            .bytes = sol_line,
            .style = .{ .foreground = .{ .rgb = pal.muted } },
        } });
        if (sol.measured_read_bw_gbps > 0.0 or sol.measured_bf16_gemm_tflops > 0.0 or sol.measured_fp8_gemm_tflops > 0.0) {
            const read_pct = if (sol.spec_bw_gbps > 0.0) (sol.measured_read_bw_gbps / sol.spec_bw_gbps) * 100.0 else 0.0;
            const bf16_pct = if (sol.spec_bf16_tflops > 0.0) (sol.measured_bf16_gemm_tflops / sol.spec_bf16_tflops) * 100.0 else 0.0;
            const fp8_pct = if (sol.spec_fp8_tflops > 0.0) (sol.measured_fp8_gemm_tflops / sol.spec_fp8_tflops) * 100.0 else 0.0;
            const meas_line = try std.fmt.allocPrint(
                a,
                "Measured microbench: read {d:.1} ({d:.1}%) · write {d:.1} · copy {d:.1} GB/s · bf16 {d:.1} TF ({d:.1}%) · fp8 {d:.1} TF ({d:.1}%)",
                .{
                    sol.measured_read_bw_gbps,
                    read_pct,
                    sol.measured_write_bw_gbps,
                    sol.measured_copy_bw_gbps,
                    sol.measured_bf16_gemm_tflops,
                    bf16_pct,
                    sol.measured_fp8_gemm_tflops,
                    fp8_pct,
                },
            );
            try session.append(.{ .text = .{
                .bytes = meas_line,
                .style = .{ .foreground = .{ .rgb = pal.muted } },
            } });
        }
        try session.append(.{ .spacer = 1 });
    }

    const cols = [_]tui.Column{
        .{ .title = "case", .alignment = .left },
        .{ .title = "median us", .alignment = .right },
        .{ .title = "p95 us", .alignment = .right },
        .{ .title = "jitter", .alignment = .left },
        .{ .title = "achieved", .alignment = .right },
        .{ .title = "bound", .alignment = .left },
        .{ .title = "% SoL", .alignment = .left },
        .{ .title = "regs / smem", .alignment = .right },
        .{ .title = "delta", .alignment = .right },
    };

    // Preserve family encounter order
    var families: std.ArrayList([]const u8) = .empty;
    defer families.deinit(gpa);
    for (rows) |r| {
        var found = false;
        for (families.items) |f| {
            if (std.mem.eql(u8, f, r.family)) {
                found = true;
                break;
            }
        }
        if (!found) try families.append(gpa, r.family);
    }

    for (families.items) |fam| {
        var fam_arena = std.heap.ArenaAllocator.init(gpa);
        defer fam_arena.deinit();
        const a = fam_arena.allocator();

        var table_rows: std.ArrayList([]const []const u8) = .empty;
        for (rows) |r| {
            if (!std.mem.eql(u8, r.family, fam)) continue;
            const med_s = try std.fmt.allocPrint(a, "{d:.2}", .{r.median_us});
            const p95_s = try std.fmt.allocPrint(a, "{d:.2}", .{r.p95_us});
            const spark_raw = try formatSparkline(a, r.trials_us, 12);
            const spark_s = try styledText(a, spark_raw, .{ .foreground = .{ .rgb = pal.density } }, session.color);
            const sol_bar = try formatSolBar(a, r.pct_sol, r.suspect, pal, session.color);
            const regs_s = if (r.num_regs > 0 or r.smem_bytes > 0)
                try std.fmt.allocPrint(a, "{d}r / {d}B", .{ r.num_regs, r.smem_bytes })
            else
                "-";
            const delta_s = try formatDeltaCell(a, effectiveDeltaPct(r, baselines), pal, session.color);

            const cells = try a.dupe([]const u8, &.{
                try formatCaseLabel(a, r),
                med_s,
                p95_s,
                spark_s,
                r.achieved_str,
                r.regime.label(),
                sol_bar,
                regs_s,
                delta_s,
            });
            try table_rows.append(a, cells);
        }

        try session.append(.{ .text = .{
            .bytes = fam,
            .style = .{ .foreground = .{ .rgb = pal.selected }, .bold = true },
        } });
        try session.append(.{ .table = .{
            .columns = &cols,
            .rows = table_rows.items,
            .header = true,
            .rules = .none,
        } });
        try session.append(.{ .spacer = 1 });
    }

    // Roofline plot (rendered via `tui.Image` + optional PNG save)
    var img_id: u32 = 100;
    if (rows.len > 0) {
        const roofline = try renderRooflineRgb(gpa, sol, rows, pal);
        defer gpa.free(roofline.rgb);
        if (opts.save_png_dir) |dir| {
            try savePlotPng(gpa, io, dir, "roofline.png", roofline.rgb, roofline.width, roofline.height);
        }
        try session.append(.{ .image = .{
            .rgb = roofline.rgb,
            .width = roofline.width,
            .height = roofline.height,
            .columns = 80,
            .rows = 22,
            .id = img_id,
            .alt = "[roofline plot rendered; pass --save-png <dir> for PNG output]",
        } });
        img_id += 1;
        try session.append(.{ .spacer = 1 });
    }

    // Dynamic scaling curves (one per distinct `.dynamic_group` with >= 2 points)
    var groups: std.ArrayList([]const u8) = .empty;
    defer groups.deinit(gpa);
    for (rows) |r| {
        const g = r.dynamic_group orelse continue;
        var seen = false;
        for (groups.items) |existing| {
            if (std.mem.eql(u8, existing, g)) {
                seen = true;
                break;
            }
        }
        if (!seen) try groups.append(gpa, g);
    }

    for (groups.items) |g| {
        var group_rows: std.ArrayList(BenchCaseReport) = .empty;
        defer group_rows.deinit(gpa);
        for (rows) |r| {
            if (r.dynamic_group) |rg| {
                if (std.mem.eql(u8, rg, g)) try group_rows.append(gpa, r);
            }
        }
        if (group_rows.items.len < 2) continue;

        const scaling = try renderScalingRgb(gpa, g, group_rows.items, baselines, pal);
        defer gpa.free(scaling.rgb);
        if (opts.save_png_dir) |dir| {
            var fn_arena = std.heap.ArenaAllocator.init(gpa);
            defer fn_arena.deinit();
            const safe = try sanitizeFilename(fn_arena.allocator(), g);
            const fname = try std.fmt.allocPrint(fn_arena.allocator(), "scaling_{s}.png", .{safe});
            try savePlotPng(gpa, io, dir, fname, scaling.rgb, scaling.width, scaling.height);
        }
        try session.append(.{ .image = .{
            .rgb = scaling.rgb,
            .width = scaling.width,
            .height = scaling.height,
            .columns = 80,
            .rows = 18,
            .id = img_id,
            .alt = "[dynamic scaling curve rendered; pass --save-png <dir> for PNG output]",
        } });
        img_id += 1;
        try session.append(.{ .spacer = 1 });
    }

    try session.finish();
}

// ============================================================================
// Fullscreen Interactive Explorer (`--fullscreen`)
// ============================================================================

const SortColumn = enum {
    default,
    latency,
    pct_sol,
    delta,

    fn label(self: SortColumn) []const u8 {
        return switch (self) {
            .default => "default",
            .latency => "latency",
            .pct_sol => "% SoL",
            .delta => "delta",
        };
    }
};

fn runFullscreenExplorer(
    gpa: std.mem.Allocator,
    io: std.Io,
    env_map: ?*const std.process.Environ.Map,
    sol: sol_bench.SolCalibration,
    rows: []const BenchCaseReport,
    baselines: []const BaselineEntry,
    opts: ReportOptions,
    pal: *const Palette,
) !void {
    var session: tui.Tui = try .init(gpa, io, .{
        .pool = null,
        .mode = .fullscreen,
        .input = true,
        .mouse = true,
        .images = .automatic,
        .light_background = opts.light,
        .environment = env_map,
        .output = .stdout(),
        .input_file = .stdin(),
    });
    defer session.deinit();

    var filter_input: tui.LineInput = .{};
    var searching = false;
    var show_detail = false;
    var sort_col: SortColumn = .default;
    var sort_desc = true;
    var selected: usize = 0;
    var scroll_state: tui.ScrollState = .{ .follow_end = false };

    const Item = struct {
        row_idx: usize,
        fuzzy_score: i64,
    };
    var visible: std.ArrayList(Item) = .empty;
    defer visible.deinit(gpa);

    const cols = [_]tui.Column{
        .{ .title = "family", .alignment = .left },
        .{ .title = "case", .alignment = .left },
        .{ .title = "median us", .alignment = .right },
        .{ .title = "p95 us", .alignment = .right },
        .{ .title = "jitter", .alignment = .left },
        .{ .title = "achieved", .alignment = .right },
        .{ .title = "bound", .alignment = .left },
        .{ .title = "% SoL", .alignment = .left },
        .{ .title = "regs / smem", .alignment = .right },
        .{ .title = "delta", .alignment = .right },
    };

    while (true) {
        // Filter + sort visible indices
        visible.clearRetainingCapacity();
        const query = filter_input.text();
        for (rows, 0..) |r, idx| {
            if (query.len == 0) {
                try visible.append(gpa, .{ .row_idx = idx, .fuzzy_score = 0 });
                continue;
            }
            var best: ?i64 = null;
            for ([_][]const u8{ r.case_id, r.op_name, r.family, r.shape_str }) |field| {
                if (tui.fuzzy.score(query, field)) |sc| {
                    if (best == null or sc < best.?) best = sc;
                }
            }
            if (best) |sc| try visible.append(gpa, .{ .row_idx = idx, .fuzzy_score = sc });
        }

        const SortCtx = struct {
            all_rows: []const BenchCaseReport,
            all_bases: []const BaselineEntry,
            col: SortColumn,
            desc: bool,
            has_query: bool,

            fn lessThan(ctx: @This(), a: Item, b: Item) bool {
                const ra = ctx.all_rows[a.row_idx];
                const rb = ctx.all_rows[b.row_idx];
                const cmp: i8 = switch (ctx.col) {
                    .default => blk: {
                        if (ctx.has_query and a.fuzzy_score != b.fuzzy_score) {
                            break :blk if (a.fuzzy_score < b.fuzzy_score) -1 else 1;
                        }
                        break :blk if (a.row_idx < b.row_idx) -1 else if (a.row_idx > b.row_idx) 1 else 0;
                    },
                    .latency => if (ra.median_us < rb.median_us) -1 else if (ra.median_us > rb.median_us) 1 else 0,
                    .pct_sol => if (ra.pct_sol < rb.pct_sol) -1 else if (ra.pct_sol > rb.pct_sol) 1 else 0,
                    .delta => blk: {
                        const da = effectiveDeltaPct(ra, ctx.all_bases) orelse -1e18;
                        const db = effectiveDeltaPct(rb, ctx.all_bases) orelse -1e18;
                        break :blk if (da < db) -1 else if (da > db) 1 else 0;
                    },
                };
                if (ctx.col == .default) return cmp < 0;
                return if (ctx.desc) cmp > 0 else cmp < 0;
            }
        };
        std.mem.sort(Item, visible.items, SortCtx{
            .all_rows = rows,
            .all_bases = baselines,
            .col = sort_col,
            .desc = sort_desc,
            .has_query = query.len > 0,
        }, SortCtx.lessThan);

        if (visible.items.len == 0) {
            selected = 0;
        } else if (selected >= visible.items.len) {
            selected = visible.items.len - 1;
        }

        // Build current frame into session.arena
        const a = session.arena;
        const dev_name = if (sol.deviceName().len > 0) sol.deviceName() else "CUDA Device";
        const top_bar = try std.fmt.allocPrint(
            a,
            " {s} (sm_{d}) · {s}spec mem {d:.0} GB/s · bf16 {d:.0} / fp8 {d:.0} TF · sort: {s} ({s})",
            .{
                dev_name,
                sol.sm_arch,
                if (opts.run_meta.sm_clock) |clock|
                    try std.fmt.allocPrint(a, "{s} · ", .{try formatClockHeader(a, clock, rows)})
                else
                    "",
                sol.spec_bw_gbps,
                sol.spec_bf16_tflops,
                sol.spec_fp8_tflops,
                sort_col.label(),
                if (sort_desc) "desc" else "asc",
            },
        );

        var t_rows: std.ArrayList([]const []const u8) = .empty;
        for (visible.items) |it| {
            const r = rows[it.row_idx];
            const med_s = try std.fmt.allocPrint(a, "{d:.2}", .{r.median_us});
            const p95_s = try std.fmt.allocPrint(a, "{d:.2}", .{r.p95_us});
            const spark_raw = try formatSparkline(a, r.trials_us, 10);
            const sol_bar = try formatSolBar(a, r.pct_sol, r.suspect, pal, session.color);
            const regs_s = if (r.num_regs > 0 or r.smem_bytes > 0)
                try std.fmt.allocPrint(a, "{d}r/{d}B", .{ r.num_regs, r.smem_bytes })
            else
                "-";
            const delta_s = try formatDeltaCell(a, effectiveDeltaPct(r, baselines), pal, session.color);
            const cells = try a.dupe([]const u8, &.{
                r.family,
                try formatCaseLabel(a, r),
                med_s,
                p95_s,
                spark_raw,
                r.achieved_str,
                r.regime.label(),
                sol_bar,
                regs_s,
                delta_s,
            });
            try t_rows.append(a, cells);
        }

        const table_node: tui.Node = .{ .table = .{
            .columns = &cols,
            .rows = t_rows.items,
            .header = true,
            .rules = .none,
            .selected = if (visible.items.len > 0) selected else null,
        } };

        const footer_node: tui.Node = if (searching)
            try filter_input.node(a, " / ")
        else blk: {
            const hint = try std.fmt.allocPrint(
                a,
                " {d}/{d} cases · [/] filter · [1] latency [2] %SoL [3] delta [0] reset · [Enter] detail · [q] quit",
                .{ visible.items.len, rows.len },
            );
            break :blk .{ .text = .{
                .bytes = hint,
                .style = .{ .foreground = .{ .rgb = pal.muted }, .background = .{ .rgb = pal.raised } },
                .overflow = .clip,
            } };
        };

        const tracks = [_]tui.Track{
            .{
                .node = .{ .text = .{
                    .bytes = top_bar,
                    .style = .{ .foreground = .{ .rgb = pal.ink }, .background = .{ .rgb = pal.raised }, .bold = true },
                    .overflow = .clip,
                } },
                .basis = .{ .cells = 1 },
            },
            .{
                .node = .{ .scroll = .{
                    .child = &table_node,
                    .state = &scroll_state,
                } },
                .grow = 1,
            },
            .{
                .node = footer_node,
                .basis = .{ .cells = 1 },
            },
        };
        const root: tui.Node = .{ .axis = .{
            .direction = .vertical,
            .children = &tracks,
        } };

        var overlays_buf: [1]tui.layout.Overlay = undefined;
        var overlays: []const tui.layout.Overlay = &.{};
        var spark_comp: SparklineComponent = .{ .trials_us = &.{}, .color = pal.selected };

        if (show_detail and visible.items.len > 0) {
            const r = rows[visible.items[selected].row_idx];
            spark_comp = .{ .trials_us = r.trials_us, .color = pal.selected, .max_cols = 40 };
            const detail_children = try buildDetailNodes(a, r, baselines, pal, &spark_comp);
            const ow: u16 = @min(@max(session.size.col -| 8, 48), 84);
            const oh: u32 = @min(@max(session.size.row -| 4, 14), 22);
            const ox: u16 = (session.size.col -| ow) / 2;
            const oy: u32 = (session.size.row -| @as(u16, @intCast(oh))) / 2;
            overlays_buf[0] = .{
                .node = .{ .box = .{
                    .children = detail_children,
                    .border = .rounded,
                    .title = r.case_id,
                    .background = .{ .rgb = pal.window },
                    .border_color = .{ .rgb = pal.selected },
                    .padding = .{ .top = 1, .bottom = 1, .left = 2, .right = 2 },
                } },
                .column = ox,
                .row = oy,
                .width = ow,
                .height = oh,
            };
            overlays = overlays_buf[0..1];
        }

        try session.presentWithOverlays(root, .{}, overlays);

        const ev = (try session.nextEvent(null)) orelse continue;
        switch (ev) {
            .key => |key| {
                if (searching) {
                    switch (filter_input.handle(key)) {
                        .submit => searching = false,
                        .cancel => {
                            filter_input.clear();
                            searching = false;
                        },
                        .editing => {},
                    }
                    continue;
                }
                if (key.mods.ctrl and key.code == .char and key.code.char == 'c') break;
                switch (key.code) {
                    .escape => {
                        if (show_detail) {
                            show_detail = false;
                        } else if (filter_input.len > 0) {
                            filter_input.clear();
                        } else {
                            break;
                        }
                    },
                    .enter => if (visible.items.len > 0) {
                        show_detail = !show_detail;
                    },
                    .up => if (selected > 0) {
                        selected -= 1;
                        if (selected + 2 < scroll_state.top) scroll_state.scroll(-1);
                    },
                    .down => if (selected + 1 < visible.items.len) {
                        selected += 1;
                        if (selected + 4 > scroll_state.top + scroll_state.viewport_rows) scroll_state.scroll(1);
                    },
                    .page_up => {
                        const step = @max(@as(usize, 1), @as(usize, scroll_state.viewport_rows) -| 2);
                        selected -|= step;
                        scroll_state.page(-1);
                    },
                    .page_down => {
                        const step = @max(@as(usize, 1), @as(usize, scroll_state.viewport_rows) -| 2);
                        if (visible.items.len > 0) selected = @min(selected + step, visible.items.len - 1);
                        scroll_state.page(1);
                    },
                    .home => {
                        selected = 0;
                        scroll_state.home();
                    },
                    .end => {
                        if (visible.items.len > 0) selected = visible.items.len - 1;
                        scroll_state.end();
                    },
                    .char => |cp| switch (cp) {
                        'q' => break,
                        '/' => {
                            show_detail = false;
                            searching = true;
                        },
                        'j' => if (selected + 1 < visible.items.len) {
                            selected += 1;
                            if (selected + 4 > scroll_state.top + scroll_state.viewport_rows) scroll_state.scroll(1);
                        },
                        'k' => if (selected > 0) {
                            selected -= 1;
                            if (selected + 2 < scroll_state.top) scroll_state.scroll(-1);
                        },
                        'g' => {
                            selected = 0;
                            scroll_state.home();
                        },
                        'G' => {
                            if (visible.items.len > 0) selected = visible.items.len - 1;
                            scroll_state.end();
                        },
                        '0' => {
                            sort_col = .default;
                            sort_desc = true;
                        },
                        '1' => {
                            if (sort_col == .latency) sort_desc = !sort_desc else {
                                sort_col = .latency;
                                sort_desc = false;
                            }
                        },
                        '2' => {
                            if (sort_col == .pct_sol) sort_desc = !sort_desc else {
                                sort_col = .pct_sol;
                                sort_desc = true;
                            }
                        },
                        '3' => {
                            if (sort_col == .delta) sort_desc = !sort_desc else {
                                sort_col = .delta;
                                sort_desc = true;
                            }
                        },
                        else => {},
                    },
                    else => {},
                }
            },
            .mouse => |m| {
                if (m.kind == .scroll) {
                    if (m.button == .wheel_up and selected > 0) {
                        selected -= 1;
                        scroll_state.scroll(-1);
                    } else if (m.button == .wheel_down and selected + 1 < visible.items.len) {
                        selected += 1;
                        scroll_state.scroll(1);
                    }
                }
            },
            .resize, .focus, .paste => {},
        }
    }

    try session.finish();
}

fn buildDetailNodes(
    a: std.mem.Allocator,
    r: BenchCaseReport,
    baselines: []const BaselineEntry,
    pal: *const Palette,
    spark_comp: *const SparklineComponent,
) ![]const tui.Node {
    var nodes: std.ArrayList(tui.Node) = .empty;
    const ink_style: tui.Style = .{ .foreground = .{ .rgb = pal.ink } };
    const muted_style: tui.Style = .{ .foreground = .{ .rgb = pal.muted } };

    try nodes.append(a, .{ .text = .{
        .bytes = try std.fmt.allocPrint(a, "op: {s}   family: {s}   group: {s}", .{ r.op_name, r.family, r.dynamic_group orelse "-" }),
        .style = .{ .foreground = .{ .rgb = pal.selected }, .bold = true },
    } });
    try nodes.append(a, .{ .text = .{
        .bytes = try std.fmt.allocPrint(a, "shape: {s}", .{r.shape_str}),
        .style = ink_style,
    } });
    try nodes.append(a, .{ .text = .{
        .bytes = try std.fmt.allocPrint(a, "latency: median {d:.2} us   p95 {d:.2} us   trials {d}", .{ r.median_us, r.p95_us, r.trials_us.len }),
        .style = ink_style,
    } });
    try nodes.append(a, .{ .text = .{
        .bytes = try std.fmt.allocPrint(
            a,
            "roofline: {d:.2} TF  |  {d:.1} GB/s  |  AI {d:.2} F/B  |  {s}  ({d:.1}% SoL)",
            .{ r.achieved_tflops, r.achieved_gbps, r.arithmetic_intensity, r.regime.label(), r.pct_sol },
        ),
        .style = ink_style,
    } });
    try nodes.append(a, .{ .text = .{
        .bytes = try std.fmt.allocPrint(a, "CUfunction: {d} regs/thread   {d} bytes shared mem", .{ r.num_regs, r.smem_bytes }),
        .style = muted_style,
    } });

    if (r.sm_clock) |clock| {
        var thr_buf: [64]u8 = undefined;
        const thr_tags = bench_clock.formatThrottleReasons(&thr_buf, clock.throttle_reasons orelse 0);
        const clk_line = if (thr_tags.len > 0)
            try std.fmt.allocPrint(
                a,
                "SM clock: {d}–{d} MHz (med {d:.0})  |  {d:.1}% drift  |  thr[{s}]",
                .{ clock.min_mhz, clock.max_mhz, clock.median_mhz, clock.drift_pct, thr_tags },
            )
        else
            try std.fmt.allocPrint(
                a,
                "SM clock: {d}–{d} MHz (med {d:.0})  |  {d:.1}% drift",
                .{ clock.min_mhz, clock.max_mhz, clock.median_mhz, clock.drift_pct },
            );
        try nodes.append(a, .{ .text = .{
            .bytes = clk_line,
            .style = if (clock.drifted or clock.throttled())
                .{ .foreground = .{ .rgb = pal.warning }, .bold = true }
            else
                muted_style,
        } });
    }

    if (effectiveDeltaPct(r, baselines)) |d| {
        try nodes.append(a, .{ .text = .{
            .bytes = try std.fmt.allocPrint(a, "vs baseline: {s}{d:.2}%", .{ if (d >= 0.0) "+" else "", d }),
            .style = .{ .foreground = .{ .rgb = if (d >= 0.0) pal.success else pal.failure }, .bold = true },
        } });
    }

    try nodes.append(a, .{ .spacer = 1 });
    try nodes.append(a, .{ .text = .{ .bytes = "trial jitter:", .style = muted_style } });
    try nodes.append(a, .{ .custom = tui.Component.init(SparklineComponent, spark_comp) });

    // Compact 8-bin trial latency histogram
    if (r.trials_us.len > 0) {
        var min_v: f64 = r.trials_us[0];
        var max_v: f64 = r.trials_us[0];
        for (r.trials_us[1..]) |v| {
            if (v < min_v) min_v = v;
            if (v > max_v) max_v = v;
        }
        var bins: [8]usize = @splat(0);
        var max_bin: usize = 1;
        const span = max_v - min_v;
        for (r.trials_us) |v| {
            const bi: usize = if (span <= 1e-12) 0 else @intFromFloat(@min(7.0, @floor(((v - min_v) / span) * 7.999)));
            bins[bi] += 1;
            if (bins[bi] > max_bin) max_bin = bins[bi];
        }
        var hist_w: std.Io.Writer.Allocating = .init(a);
        try hist_w.writer.print("hist [{d:.1}..{d:.1} us]: ", .{ min_v, max_v });
        for (bins) |cnt| {
            const lvl: usize = if (cnt == 0) 0 else @min(7, (cnt * 7 + max_bin - 1) / max_bin);
            try hist_w.writer.writeAll(if (cnt == 0) "·" else spark_levels[lvl]);
        }
        try nodes.append(a, .{ .text = .{ .bytes = hist_w.written(), .style = muted_style } });
    }

    try nodes.append(a, .{ .spacer = 1 });
    try nodes.append(a, .{ .text = .{ .bytes = "[Enter / Esc] close", .style = muted_style } });
    return nodes.items;
}

// ============================================================================
// 4. Structured JSONL Export / Baseline Compare Loader
// ============================================================================

fn writeJsonString(writer: *std.Io.Writer, s: []const u8) !void {
    try writer.writeByte('"');
    for (s) |c| {
        switch (c) {
            '"' => try writer.writeAll("\\\""),
            '\\' => try writer.writeAll("\\\\"),
            '\n' => try writer.writeAll("\\n"),
            '\r' => try writer.writeAll("\\r"),
            '\t' => try writer.writeAll("\\t"),
            else => {
                if (c < 0x20) {
                    try writer.print("\\u{x:0>4}", .{c});
                } else {
                    try writer.writeByte(c);
                }
            },
        }
    }
    try writer.writeByte('"');
}

pub fn writeBenchJsonl(
    io: std.Io,
    path: []const u8,
    sol: sol_bench.SolCalibration,
    rows: []const BenchCaseReport,
) !void {
    try writeBenchJsonlWithMeta(io, path, .{}, sol, rows);
}

pub fn writeBenchJsonlWithMeta(
    io: std.Io,
    path: []const u8,
    meta: RunMeta,
    sol: sol_bench.SolCalibration,
    rows: []const BenchCaseReport,
) !void {
    if (std.fs.path.dirname(path)) |parent| {
        if (parent.len > 0) try std.Io.Dir.cwd().createDirPath(io, parent);
    }
    const file = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);
    var buf: [16 * 1024]u8 = undefined;
    var fw = file.writer(io, &buf);
    const w = &fw.interface;

    // Schema v2 provenance & cubin-freshness record
    try w.print("{{\"kind\":\"run_meta\",\"schema_version\":{d},\"git_rev\":", .{meta.schema_version});
    try writeJsonString(w, meta.git_rev);
    try w.writeAll(",\"env\":");
    try writeJsonString(w, meta.env);
    try w.print(",\"timestamp_unix_s\":{d},\"timing_backend\":", .{meta.timestamp_unix_s});
    try writeJsonString(w, meta.timing_backend);
    try w.writeAll(",\"l2_mode\":");
    try writeJsonString(w, meta.l2_mode);
    try ClockSummary.writeField(w, meta.sm_clock);
    try w.writeAll(",\"cubin_hashes\":{");
    for (meta.cubin_hashes, 0..) |ch, idx| {
        if (idx > 0) try w.writeByte(',');
        try writeJsonString(w, ch.name);
        try w.writeByte(':');
        try writeJsonString(w, &ch.sha256);
    }
    try w.writeAll("}}\n");

    // Header record: authoritative spec-sheet SoL ceilings + informational live microbenchmarks
    try w.writeAll("{\"kind\":\"sol_calibration\",\"device_name\":");
    try writeJsonString(w, sol.deviceName());
    try w.writeAll(",\"sol_source\":");
    try writeJsonString(w, sol.sol_source.label());
    try w.writeAll(",\"spec_label\":");
    try writeJsonString(w, sol.specLabel());
    try w.print(
        ",\"sm_arch\":{d},\"sm_count\":{d},\"l2_cache_bytes\":{d},\"driver_version\":{d},\"spec_bw_gbps\":{d:.4},\"spec_bf16_tflops\":{d:.4},\"spec_fp8_tflops\":{d:.4},\"spec_fp8_fast_accum_tflops\":{d:.4},\"spec_mxfp8_tflops\":{d:.4},\"measured_read_bw_gbps\":{d:.4},\"measured_write_bw_gbps\":{d:.4},\"measured_copy_bw_gbps\":{d:.4},\"measured_bf16_gemm_tflops\":{d:.4},\"measured_fp8_gemm_tflops\":{d:.4},\"measured_mxfp8_gemm_tflops\":{d:.4}}}\n",
        .{
            sol.sm_arch,
            sol.sm_count,
            sol.l2_cache_bytes,
            sol.driver_version,
            sol.spec_bw_gbps,
            sol.spec_bf16_tflops,
            sol.spec_fp8_tflops,
            sol.spec_fp8_fast_accum_tflops,
            sol.spec_mxfp8_tflops,
            sol.measured_read_bw_gbps,
            sol.measured_write_bw_gbps,
            sol.measured_copy_bw_gbps,
            sol.measured_bf16_gemm_tflops,
            sol.measured_fp8_gemm_tflops,
            sol.measured_mxfp8_gemm_tflops,
        },
    );

    for (rows) |r| {
        try w.writeAll("{\"kind\":\"bench_case\",\"op_name\":");
        try writeJsonString(w, r.op_name);
        try w.writeAll(",\"family\":");
        try writeJsonString(w, r.family);
        try w.writeAll(",\"case_id\":");
        try writeJsonString(w, r.case_id);
        try w.writeAll(",\"dynamic_group\":");
        if (r.dynamic_group) |g| try writeJsonString(w, g) else try w.writeAll("null");
        try w.writeAll(",\"shape\":");
        try writeJsonString(w, r.shape_str);
        try w.print(
            ",\"dynamic_extent\":{d},\"median_us\":{d:.4},\"p95_us\":{d:.4},\"achieved_tflops\":{d:.4},\"achieved_gbps\":{d:.4},\"arithmetic_intensity\":{d:.4},\"regime\":\"{s}\",\"pct_sol\":{d:.3},\"suspect\":{},\"flop_count\":{d},\"read_bytes\":{d},\"write_bytes\":{d},\"compute_unit\":",
            .{
                r.dynamic_extent,
                r.median_us,
                r.p95_us,
                r.achieved_tflops,
                r.achieved_gbps,
                r.arithmetic_intensity,
                r.regime.label(),
                r.pct_sol,
                r.suspect,
                r.flop_count,
                r.read_bytes,
                r.write_bytes,
            },
        );
        try writeJsonString(w, r.compute_unit);
        try ClockSummary.writeField(w, r.sm_clock);
        try w.print(
            ",\"t_mem_us\":{d:.4},\"t_compute_us\":{d:.4},\"t_sol_us\":{d:.4}",
            .{
                r.t_mem_us,
                r.t_compute_us,
                r.t_sol_us,
            },
        );
        if (r.kernel_sum_us) |ks| {
            try w.print(",\"kernel_sum_us\":{d:.4},\"kernel_count\":{d}", .{ ks, r.kernel_count });
        }
        try w.print(
            ",\"num_regs\":{d},\"smem_bytes\":{d}}}\n",
            .{
                r.num_regs,
                r.smem_bytes,
            },
        );
    }

    try w.flush();
}

fn jsonFloat(val: std.json.Value) ?f64 {
    return switch (val) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}

pub fn loadCompareJsonl(
    gpa: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
) ![]BaselineEntry {
    const content = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 * 1024 * 1024));
    defer gpa.free(content);

    var entries: std.ArrayList(BaselineEntry) = .empty;
    errdefer {
        for (entries.items) |e| gpa.free(e.case_id);
        entries.deinit(gpa);
    }

    var lines = std.mem.splitScalar(u8, content, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0) continue;
        const parsed = std.json.parseFromSlice(std.json.Value, gpa, line, .{}) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => continue,
        };
        defer parsed.deinit();
        if (parsed.value != .object) continue;
        const obj = parsed.value.object;
        if (obj.get("kind")) |k| {
            if (k == .string and !std.mem.eql(u8, k.string, "bench_case")) continue;
        }
        const id_val = obj.get("case_id") orelse continue;
        if (id_val != .string) continue;
        const med_val = obj.get("median_us") orelse continue;
        const median_us = jsonFloat(med_val) orelse continue;
        const tflops = if (obj.get("achieved_tflops")) |v| jsonFloat(v) orelse 0.0 else 0.0;
        const gbps = if (obj.get("achieved_gbps")) |v| jsonFloat(v) orelse 0.0 else 0.0;

        const duped_id = try gpa.dupe(u8, id_val.string);
        errdefer gpa.free(duped_id);
        try entries.append(gpa, .{
            .case_id = duped_id,
            .median_us = median_us,
            .achieved_tflops = tflops,
            .achieved_gbps = gbps,
        });
    }

    return entries.toOwnedSlice(gpa);
}

pub fn freeBaselines(gpa: std.mem.Allocator, entries: []const BaselineEntry) void {
    for (entries) |e| gpa.free(e.case_id);
    gpa.free(entries);
}

// ============================================================================
// 5. Chrome Trace Export (opens directly in `Kit.zig/examples/trace_viewer.zig`)
// ============================================================================

fn writeBenchmarkChromeTraceJson(
    gpa: std.mem.Allocator,
    writer: *std.Io.Writer,
    rows: []const BenchCaseReport,
) !void {
    // Assign one display track (tid) per op family so trace_viewer groups ops cleanly.
    var families: std.ArrayList([]const u8) = .empty;
    defer families.deinit(gpa);
    for (rows) |r| {
        var found = false;
        for (families.items) |f| {
            if (std.mem.eql(u8, f, r.family)) {
                found = true;
                break;
            }
        }
        if (!found) try families.append(gpa, r.family);
    }

    try writer.writeAll("{\"displayTimeUnit\":\"ns\",\"traceEvents\":[\n");
    var first = true;

    for (families.items, 0..) |fam, tid| {
        if (!first) try writer.writeAll(",\n");
        first = false;
        try writer.print("{{\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":0,\"tid\":{d},\"args\":{{\"name\":", .{tid});
        try writeJsonString(writer, fam);
        try writer.writeAll("}}");
    }

    var cursor_us: f64 = 0.0;
    for (rows) |r| {
        var tid: usize = 0;
        for (families.items, 0..) |fam, i| {
            if (std.mem.eql(u8, fam, r.family)) {
                tid = i;
                break;
            }
        }
        const dur_us = @max(r.median_us, 0.001);
        if (!first) try writer.writeAll(",\n");
        first = false;
        try writer.writeAll("{\"name\":");
        try writeJsonString(writer, r.case_id);
        try writer.writeAll(",\"cat\":");
        try writeJsonString(writer, r.op_name);
        try writer.print(
            ",\"ph\":\"X\",\"ts\":{d:.3},\"dur\":{d:.3},\"pid\":0,\"tid\":{d},\"args\":{{\"median_us\":{d:.3},\"p95_us\":{d:.3},\"pct_sol\":{d:.2},\"regime\":\"{s}\",\"num_regs\":{d},\"smem_bytes\":{d}}}}}",
            .{
                cursor_us,
                dur_us,
                tid,
                r.median_us,
                r.p95_us,
                r.pct_sol,
                r.regime.label(),
                r.num_regs,
                r.smem_bytes,
            },
        );
        cursor_us += dur_us + 2.0;
    }

    try writer.writeAll("\n]}\n");
}

/// Writes a Chrome Trace Event Format file (plain `.json` or gzip-compressed `.json.gz`)
/// compatible with `Kit.zig`'s `trace_viewer.zig` and Perfetto.
pub fn writeChromeTrace(
    gpa: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    rows: []const BenchCaseReport,
) !void {
    if (std.fs.path.dirname(path)) |parent| {
        if (parent.len > 0) try std.Io.Dir.cwd().createDirPath(io, parent);
    }
    const file = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);
    var file_buf: [64 * 1024]u8 = undefined;
    var fw = file.writer(io, &file_buf);

    if (std.mem.endsWith(u8, path, ".gz")) {
        const flate = std.compress.flate;
        const gzip = try gpa.create(struct { compress: flate.Compress, window: [flate.max_window_len]u8 });
        defer gpa.destroy(gzip);
        gzip.compress = try .init(&fw.interface, &gzip.window, .gzip, .fastest);
        try writeBenchmarkChromeTraceJson(gpa, &gzip.compress.writer, rows);
        try gzip.compress.finish();
    } else {
        try writeBenchmarkChromeTraceJson(gpa, &fw.interface, rows);
    }
    try fw.interface.flush();
}

// ============================================================================
// Unit tests
// ============================================================================

test "clock headers and labels flag drift and active throttling without cluttering stable rows" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const base_row: BenchCaseReport = .{
        .op_name = "axpby",
        .family = "elementwise",
        .case_id = "axpby_f32_250000",
        .shape_str = "250000",
        .median_us = 20.0,
        .p95_us = 21.0,
        .trials_us = &.{ 20.0, 21.0 },
        .achieved_str = "50 GB/s",
        .achieved_tflops = 0.0,
        .achieved_gbps = 50.0,
        .arithmetic_intensity = 0.0,
        .regime = .read_bw,
        .pct_sol = 50.0,
        .suspect = false,
    };

    try std.testing.expectEqualStrings("axpby_f32_250000", try formatCaseLabel(a, base_row));

    var stable = base_row;
    stable.sm_clock = .{
        .min_mhz = 2505,
        .max_mhz = 2520,
        .median_mhz = 2505.0,
        .sample_count = 3,
        .drift_pct = 0.6,
        .drifted = false,
        .throttle_reasons = bench_clock.ThrottleReasons.gpu_idle | bench_clock.ThrottleReasons.app_clocks,
    };
    try std.testing.expectEqualStrings("axpby_f32_250000", try formatCaseLabel(a, stable));

    var drifted_only = base_row;
    drifted_only.sm_clock = .{
        .min_mhz = 2600,
        .max_mhz = 2800,
        .median_mhz = 2600.0,
        .sample_count = 3,
        .drift_pct = 7.1,
        .drifted = true,
        .throttle_reasons = bench_clock.ThrottleReasons.gpu_idle,
    };
    try std.testing.expectEqualStrings("!SM 7.1%  axpby_f32_250000", try formatCaseLabel(a, drifted_only));

    var thr_only = base_row;
    thr_only.sm_clock = .{
        .min_mhz = 2400,
        .max_mhz = 2400,
        .median_mhz = 2400.0,
        .sample_count = 3,
        .drift_pct = 0.0,
        .drifted = false,
        .throttle_reasons = bench_clock.ThrottleReasons.hw_thermal_slowdown,
    };
    try std.testing.expectEqualStrings("!THR[hw_therm]  axpby_f32_250000", try formatCaseLabel(a, thr_only));

    var both = base_row;
    both.sm_clock = .{
        .min_mhz = 2300,
        .max_mhz = 2500,
        .median_mhz = 2400.0,
        .sample_count = 3,
        .drift_pct = 8.0,
        .drifted = true,
        .throttle_reasons = bench_clock.ThrottleReasons.sw_power_cap | bench_clock.ThrottleReasons.hw_thermal_slowdown,
    };
    try std.testing.expectEqualStrings("!SM 8.0%,THR[sw_pwr,hw_therm]  axpby_f32_250000", try formatCaseLabel(a, both));

    const hdr_stable = try formatClockHeader(a, stable.sm_clock.?, &.{stable});
    try std.testing.expect(!std.mem.startsWith(u8, hdr_stable, "! "));
    try std.testing.expect(std.mem.indexOf(u8, hdr_stable, "thr[") == null);

    var run_both = both.sm_clock.?;
    run_both.baseline_mhz = 300;
    const hdr_both = try formatClockHeader(a, run_both, &.{ stable, both });
    try std.testing.expect(std.mem.startsWith(u8, hdr_both, "! "));
    try std.testing.expect(std.mem.indexOf(u8, hdr_both, "base 300 MHz") != null);
    try std.testing.expect(std.mem.indexOf(u8, hdr_both, "1/2 drifted") != null);
    try std.testing.expect(std.mem.indexOf(u8, hdr_both, "1/2 thr[sw_pwr,hw_therm]") != null);
}

test "clock data survives JSONL and device aggregation while recomputing median-based SoL" {
    const report = @import("report_gen_core.zig");
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fs.path.join(a, &.{ try tmp.dir.realPathFileAlloc(io, ".", a), "bench.jsonl" });
    var sol: sol_bench.SolCalibration = .{ .sm_arch = 80, .spec_bw_gbps = 100 };
    const name = "Synthetic Device";
    @memcpy(sol.device_name[0..name.len], name);
    sol.device_name_len = name.len;
    const clock: ClockSummary = .{
        .min_mhz = 1800,
        .max_mhz = 2000,
        .median_mhz = 1990.0,
        .sample_count = 3,
        .drift_pct = 10.0,
        .drifted = true,
        .throttle_reasons = bench_clock.ThrottleReasons.sw_power_cap | bench_clock.ThrottleReasons.hw_thermal_slowdown,
    };
    var run_clock = clock;
    run_clock.baseline_mhz = 300;
    const row: BenchCaseReport = .{
        .op_name = "axpby",
        .family = "elementwise",
        .case_id = "axpby_f32_250000",
        .shape_str = "250000",
        .median_us = 20.0,
        .p95_us = 40.0,
        .trials_us = &.{ 10.0, 20.0, 42.0 },
        .achieved_str = "50 GB/s",
        .achieved_tflops = 0.0,
        .achieved_gbps = 50.0,
        .arithmetic_intensity = 0.0,
        .regime = .read_bw,
        .read_bytes = 1_000_000,
        // Intentionally bogus stored pct_sol must be ignored in favor of median_us recomputation.
        .pct_sol = 99.9,
        .suspect = false,
        .sm_clock = clock,
    };
    try writeBenchJsonlWithMeta(io, path, .{ .sm_clock = run_clock }, sol, &.{row});
    const bytes = try tmp.dir.readFileAlloc(io, "bench.jsonl", a, .unlimited);
    const run = try report.parseJsonlContent(a, bytes);
    try std.testing.expectEqualDeep(run_clock, run.sm_clock.?);
    try std.testing.expectEqualDeep(clock, run.cases.items[0].sm_clock.?);
    const aggregated = try report.aggregateRuns(a, &.{&.{run}}, &.{}, &.empty, 0);
    var out: std.Io.Writer.Allocating = .init(a);
    try report.writeReportJson(&out.writer, aggregated, &.{});
    const root = (try std.json.parseFromSliceLeaky(std.json.Value, a, out.written(), .{})).object;
    const device = root.get("devices").?.array.items[0].object;
    const results = root.get("cases").?.array.items[0].object.get("results").?.object;
    const cell = results.get(device.get("id").?.string).?.object;
    try std.testing.expectEqual(@as(i64, 300), device.get("sm_clock").?.object.get("baseline_mhz").?.integer);
    try std.testing.expectEqualDeep(clock, try std.json.parseFromValueLeaky(ClockSummary, a, cell.get("sm_clock").?, .{}));
    // Moving 1 MB at 100 GB/s takes 10 us: median 20 us yields 50%, p95 40 us would yield 25%.
    try std.testing.expectEqual(@as(f64, 50.0), jsonFloat(cell.get("pct_sol").?).?);
}

test "JSONL round-trip, Chrome trace parsing, and RGB plot rasterization" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const sol: sol_bench.SolCalibration = .{
        .sm_arch = 89,
        .sm_count = 142,
        .l2_cache_bytes = 96 * 1024 * 1024,
        .driver_version = 13000,
        .spec_bw_gbps = 960.0,
        .spec_bf16_tflops = 364.2,
        .spec_fp8_tflops = 728.5,
        .spec_fp8_fast_accum_tflops = 728.5,
        .spec_mxfp8_tflops = 728.5,
        .measured_read_bw_gbps = 910.0,
        .measured_write_bw_gbps = 840.0,
        .measured_copy_bw_gbps = 875.0,
        .measured_bf16_gemm_tflops = 320.0,
        .measured_fp8_gemm_tflops = 640.0,
        .measured_mxfp8_gemm_tflops = 640.0,
    };
    const trials = [_]f64{ 101.0, 100.2, 99.8, 102.5, 100.0 };
    const rows = [_]BenchCaseReport{
        .{
            .op_name = "gemm_fp8",
            .family = "gemm",
            .case_id = "qkv_m1024",
            .dynamic_group = "qkv",
            .shape_str = "1024x12288x4096",
            .dynamic_extent = 1024,
            .median_us = 180.0,
            .p95_us = 185.0,
            .trials_us = &trials,
            .achieved_str = "572.6 TF",
            .achieved_tflops = 572.6,
            .achieved_gbps = 500.0,
            .arithmetic_intensity = 1145.0,
            .regime = .fp8_tc,
            .pct_sol = 89.5,
            .suspect = false,
            .num_regs = 128,
            .smem_bytes = 65536,
        },
        .{
            .op_name = "gemm_fp8",
            .family = "gemm",
            .case_id = "qkv_m4096",
            .dynamic_group = "qkv",
            .shape_str = "4096x12288x4096",
            .dynamic_extent = 4096,
            .median_us = 690.0,
            .p95_us = 702.0,
            .trials_us = &trials,
            .achieved_str = "597.5 TF",
            .achieved_tflops = 597.5,
            .achieved_gbps = 620.0,
            .arithmetic_intensity = 2290.0,
            .regime = .fp8_tc,
            .pct_sol = 93.4,
            .suspect = false,
            .num_regs = 128,
            .smem_bytes = 65536,
        },
    };

    const tmp_root = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(tmp_root);
    const jsonl_path = try std.fs.path.join(gpa, &.{ tmp_root, "bench.jsonl" });
    defer gpa.free(jsonl_path);
    try writeBenchJsonlWithMeta(io, jsonl_path, .{ .timing_backend = "cupti+graph", .l2_mode = "cold" }, sol, &rows);

    const jsonl_bytes = try tmp.dir.readFileAlloc(io, "bench.jsonl", gpa, .unlimited);
    defer gpa.free(jsonl_bytes);
    const first_line = std.mem.sliceTo(jsonl_bytes, '\n');
    const parsed_meta = try std.json.parseFromSlice(std.json.Value, gpa, first_line, .{});
    defer parsed_meta.deinit();
    try std.testing.expectEqualStrings("run_meta", parsed_meta.value.object.get("kind").?.string);
    try std.testing.expectEqualStrings("cupti+graph", parsed_meta.value.object.get("timing_backend").?.string);
    try std.testing.expectEqualStrings("cold", parsed_meta.value.object.get("l2_mode").?.string);
    try std.testing.expect(!parsed_meta.value.object.contains("sm_clock"));

    const loaded = try loadCompareJsonl(gpa, io, jsonl_path);
    defer freeBaselines(gpa, loaded);
    try std.testing.expectEqual(@as(usize, 2), loaded.len);
    try std.testing.expectEqualStrings("qkv_m1024", loaded[0].case_id);
    try std.testing.expectApproxEqAbs(@as(f64, 180.0), loaded[0].median_us, 1e-3);

    // Allocation failure injection on loadCompareJsonl guarantees leak-free cleanup.
    const LoadCtx = struct { io: std.Io, path: []const u8 };
    try std.testing.checkAllAllocationFailures(gpa, struct {
        fn run(a: std.mem.Allocator, ctx: LoadCtx) !void {
            const entries = try loadCompareJsonl(a, ctx.io, ctx.path);
            defer freeBaselines(a, entries);
            try std.testing.expectEqual(@as(usize, 2), entries.len);
        }
    }.run, .{LoadCtx{ .io = io, .path = jsonl_path }});

    // Chrome trace JSON parses cleanly with Kit.zig's chrome_trace.Parser
    const trace_path = try std.fs.path.join(gpa, &.{ tmp_root, "bench.trace.json" });
    defer gpa.free(trace_path);
    try writeChromeTrace(gpa, io, trace_path, &rows);
    const trace_bytes = try tmp.dir.readFileAlloc(io, "bench.trace.json", gpa, .unlimited);
    defer gpa.free(trace_bytes);

    var parse_arena: std.heap.ArenaAllocator = .init(gpa);
    defer parse_arena.deinit();
    var window: kit.json.Tokenizer.Window = undefined;
    var parser: kit.tracing.chrome_trace.Parser = .init(parse_arena.allocator(), trace_bytes, &window);
    var ev: kit.tracing.chrome_trace.Event = undefined;
    var x_events: usize = 0;
    while (try parser.next(&ev)) {
        if (ev.phase == 'X') x_events += 1;
    }
    try std.testing.expectEqual(@as(usize, 2), x_events);

    // RGB plot rasterizers render plotted data points (controlled data mutations alter RGB output) & valid PNGs
    const pal = Palette.forMode(false);
    const roof = try renderRooflineRgb(gpa, sol, &rows, pal);
    defer gpa.free(roof.rgb);
    try std.testing.expectEqual(@as(usize, roof.width) * roof.height * 3, roof.rgb.len);
    const roof_empty = try renderRooflineRgb(gpa, sol, &.{}, pal);
    defer gpa.free(roof_empty.rgb);
    try std.testing.expectEqual(roof.rgb.len, roof_empty.rgb.len);
    try std.testing.expect(!std.mem.eql(u8, roof.rgb, roof_empty.rgb));
    var shifted_rows = rows;
    shifted_rows[0].achieved_tflops = 120.0;
    shifted_rows[0].arithmetic_intensity = 40.0;
    shifted_rows[0].median_us = 850.0;
    const roof_shifted = try renderRooflineRgb(gpa, sol, &shifted_rows, pal);
    defer gpa.free(roof_shifted.rgb);
    try std.testing.expect(!std.mem.eql(u8, roof.rgb, roof_shifted.rgb));
    const png_bytes = try kit.media.png.encode(gpa, roof.rgb, roof.width, roof.height);
    defer gpa.free(png_bytes);
    try std.testing.expect(std.mem.startsWith(u8, png_bytes, "\x89PNG\r\n\x1a\n"));

    const scale = try renderScalingRgb(gpa, "qkv", &rows, loaded, pal);
    defer gpa.free(scale.rgb);
    try std.testing.expectEqual(@as(usize, scale.width) * scale.height * 3, scale.rgb.len);
    const scale_shifted = try renderScalingRgb(gpa, "qkv", &shifted_rows, loaded, pal);
    defer gpa.free(scale_shifted.rgb);
    try std.testing.expectEqual(scale.rgb.len, scale_shifted.rgb.len);
    try std.testing.expect(!std.mem.eql(u8, scale.rgb, scale_shifted.rgb));
}
