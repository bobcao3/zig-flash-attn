const std = @import("std");
const configs = @import("configs");
const quantize = @import("quantize");

const configurations = configs.ops.quantize_fp8_swizzled;
const quantize_fp8_swizzled = quantize.quantize_fp8_swizzled;

comptime {
    for (std.enums.values(configurations.Element)) |element| {
        @export(&quantize_fp8_swizzled.BlockQuantizer(element, 32, .e8m0, false).kernel, .{
            .name = configurations.kernelName(.mxfp8, element, .e8m0),
        });
        for (std.enums.values(configurations.ScaleFormat)) |format| {
            @export(&quantize_fp8_swizzled.BlockQuantizer(element, configurations.tile, format, true).kernel, .{
                .name = configurations.kernelName(.block128, element, format),
            });
            @export(&quantize_fp8_swizzled.TileQuantizer(element, format).kernel, .{
                .name = configurations.kernelName(.tile128, element, format),
            });
        }
        @export(&quantize_fp8_swizzled.RowQuantizer(element).kernel, .{
            .name = configurations.kernelName(.rowwise, element, .f32),
        });
        @export(&quantize_fp8_swizzled.HeldRowQuantizer(element, configurations.threads, configurations.row_chunks).kernel, .{
            .name = configurations.kernelName(.rowwise_held, element, .f32),
        });
        @export(&quantize_fp8_swizzled.HeldRowQuantizer(element, configurations.narrow_row_threads, 1).kernel, .{
            .name = configurations.kernelName(.rowwise_held_narrow, element, .f32),
        });
        @export(&quantize_fp8_swizzled.HeldRowQuantizer(element, configurations.threads, 1).kernel, .{
            .name = configurations.kernelName(.rowwise_held_mid, element, .f32),
        });
        @export(&quantize_fp8_swizzled.ColumnQuantizer(element, false).kernel, .{
            .name = configurations.kernelName(.mxfp8_col, element, .e8m0),
        });
        @export(&quantize_fp8_swizzled.ColumnQuantizer(element, true).kernel, .{
            .name = configurations.kernelName(.mxfp8_dual, element, .e8m0),
        });
    }
}
