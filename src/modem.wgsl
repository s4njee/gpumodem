// Every invocation owns 12 original bytes (three u32s) or four RGBA8 words.
// The packed words are explicitly little-endian, R in the least significant byte.
struct Config {
    block_count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<uniform> config: Config;
@group(0) @binding(3) var<storage, read_write> bad_pixels: atomic<u32>;

fn with_parity(rgb: u32) -> u32 {
    let p = (rgb ^ (rgb >> 8u) ^ (rgb >> 16u)) & 255u;
    return (rgb & 0xffffffu) | (p << 24u);
}

@compute @workgroup_size(128)
fn pack(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = id.x;
    if n >= config.block_count { return; }
    let a = src[n * 3u];
    let b = src[n * 3u + 1u];
    let c = src[n * 3u + 2u];
    dst[n * 4u] = with_parity(a & 0xffffffu);
    dst[n * 4u + 1u] = with_parity((a >> 24u) | ((b & 0xffffu) << 8u));
    dst[n * 4u + 2u] = with_parity((b >> 16u) | ((c & 255u) << 16u));
    dst[n * 4u + 3u] = with_parity(c >> 8u);
}

@compute @workgroup_size(128)
fn unpack(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = id.x;
    if n >= config.block_count { return; }
    let a = src[n * 4u];
    let b = src[n * 4u + 1u];
    let c = src[n * 4u + 2u];
    let d = src[n * 4u + 3u];
    let bad = u32(a != with_parity(a))
            + u32(b != with_parity(b))
            + u32(c != with_parity(c))
            + u32(d != with_parity(d));
    if bad != 0u { atomicAdd(&bad_pixels, bad); }
    let p0 = a & 0xffffffu;
    let p1 = b & 0xffffffu;
    let p2 = c & 0xffffffu;
    let p3 = d & 0xffffffu;
    dst[n * 3u] = p0 | ((p1 & 255u) << 24u);
    dst[n * 3u + 1u] = (p1 >> 8u) | ((p2 & 0xffffu) << 16u);
    dst[n * 3u + 2u] = (p2 >> 16u) | (p3 << 8u);
}
