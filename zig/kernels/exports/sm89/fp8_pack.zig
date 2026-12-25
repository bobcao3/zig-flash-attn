const std = @import("std");
const configs = @import("configs");
const quant = @import("quant");

const configurations = configs.ops.fp8_pack;
const fp8_pack = quant.fp8_pack;

comptime {
    for (std.enums.values(configurations.Element)) |element| {
        @export(&fp8_pack.BlockQuantizer(element, 32, .e8m0, false).kernel, .{
            .name = configurations.kernelName(.mxfp8, element, .e8m0),
        });
        for (std.enums.values(configurations.ScaleFormat)) |format| {
            @export(&fp8_pack.BlockQuantizer(element, configurations.tile, format, true).kernel, .{
                .name = configurations.kernelName(.groups, element, format),
            });
            @export(&fp8_pack.TileQuantizer(element, format).kernel, .{
                .name = configurations.kernelName(.weight, element, format),
            });
        }
        @export(&fp8_pack.RowQuantizer(element).kernel, .{
            .name = configurations.kernelName(.rowwise, element, .f32),
        });
        @export(&fp8_pack.HeldRowQuantizer(element, configurations.threads, configurations.row_chunks).kernel, .{
            .name = configurations.kernelName(.rowwise_held, element, .f32),
        });
        @export(&fp8_pack.HeldRowQuantizer(element, configurations.narrow_row_threads, 1).kernel, .{
            .name = configurations.kernelName(.rowwise_held_narrow, element, .f32),
        });
        @export(&fp8_pack.HeldRowQuantizer(element, configurations.threads, 1).kernel, .{
            .name = configurations.kernelName(.rowwise_held_mid, element, .f32),
        });
        @export(&fp8_pack.ColumnQuantizer(element, false).kernel, .{
            .name = configurations.kernelName(.columnwise, element, .e8m0),
        });
        @export(&fp8_pack.ColumnQuantizer(element, true).kernel, .{
            .name = configurations.kernelName(.dual, element, .e8m0),
        });
    }
}
