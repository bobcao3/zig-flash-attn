//! Deterministic length-prefixed SHA-256 key derivation for `randn` inputs,
//! content-addressed PyTorch reference cache directories, and bitwise digest verification.

const std = @import("std");
const Sha256 = std.crypto.hash.sha2.Sha256;

fn updateLenPrefixed(hasher: *Sha256, slice: []const u8) void {
    var len_le: [4]u8 = undefined;
    std.mem.writeInt(u32, &len_le, @intCast(slice.len), .little);
    hasher.update(&len_le);
    hasher.update(slice);
}

/// Deterministic 64-bit `randn` key:
/// `u64_le(SHA256(len(op) || op || len(case_id) || case_id || len(field) || field || u64_le(seed_epoch))[0..8])`.
pub fn randnKey(
    op_name: []const u8,
    case_id: []const u8,
    field_name: []const u8,
    seed_epoch: u64,
) u64 {
    var h: Sha256 = .init(.{});
    updateLenPrefixed(&h, op_name);
    updateLenPrefixed(&h, case_id);
    updateLenPrefixed(&h, field_name);
    var epoch_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &epoch_le, seed_epoch, .little);
    h.update(&epoch_le);
    const digest = h.finalResult();
    return std.mem.readInt(u64, digest[0..8], .little);
}

/// Computes a 64-character lowercase hex SHA-256 cache key for one case's cached PyTorch reference.
pub fn refCacheKey(
    op_name: []const u8,
    case_id: []const u8,
    case_spec_bytes: []const u8,
    ref_version_tag: []const u8,
) [Sha256.digest_length * 2]u8 {
    var h: Sha256 = .init(.{});
    updateLenPrefixed(&h, op_name);
    updateLenPrefixed(&h, case_id);
    updateLenPrefixed(&h, case_spec_bytes);
    updateLenPrefixed(&h, ref_version_tag);
    return std.fmt.bytesToHex(h.finalResult(), .lower);
}

/// Lowercase hex SHA-256 of raw tensor bytes (used by `.bitwise` fast path).
pub fn sha256Hex(bytes: []const u8) [Sha256.digest_length * 2]u8 {
    var digest: [Sha256.digest_length]u8 = undefined;
    Sha256.hash(bytes, &digest, .{});
    return std.fmt.bytesToHex(digest, .lower);
}
