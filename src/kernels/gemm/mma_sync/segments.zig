pub const Offsets = [*]addrspace(.global) const u32;

pub inline fn firstTileOrdinal(offsets: anytype, expert: u32) u32 {
    return offsets[expert] / 128 + expert;
}

pub inline fn ownerForRow(offsets: anytype, experts: u32, row: u32) u32 {
    var lo: u32 = 0;
    var hi = experts;
    while (lo + 1 < hi) {
        const mid = (lo + hi) / 2;
        if (offsets[mid] <= row) lo = mid else hi = mid;
    }
    return lo;
}

pub inline fn ownerForRaggedTile(offsets: anytype, experts: u32, tile: u32) u32 {
    var lo: u32 = 0;
    var hi = experts;
    while (lo + 1 < hi) {
        const mid = (lo + hi) / 2;
        if (firstTileOrdinal(offsets, mid) <= tile) lo = mid else hi = mid;
    }
    return lo;
}
