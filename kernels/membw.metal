#include <metal_stdlib>
using namespace metal;

// Read-bandwidth probes. Both read the same bytes; only the access pattern differs.
// The compare against an impossible value keeps the reads from being optimized away.

constant uint kVectors = 256;  // float4 reads per thread

// Each thread walks its own contiguous 4 KB.
kernel void membw_contiguous(device const float4* src [[buffer(0)]],
                             device uint* sink [[buffer(1)]],
                             uint tid [[thread_position_in_grid]]) {
    device const float4* p = src + ulong(tid) * kVectors;
    float4 s = 0;
    for (uint k = 0; k < kVectors; ++k) s += p[k];
    if (s.x + s.y + s.z + s.w == 1234.5f) sink[0] = tid;
}

// The 32 lanes of a simdgroup read adjacent vectors, then step by one 512-byte row.
kernel void membw_interleaved(device const float4* src [[buffer(0)]],
                              device uint* sink [[buffer(1)]],
                              uint tid [[thread_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    device const float4* p = src + ulong(tid / 32) * 32 * kVectors + lane;
    float4 s = 0;
    for (uint k = 0; k < kVectors; ++k) s += p[k * 32];
    if (s.x + s.y + s.z + s.w == 1234.5f) sink[0] = tid;
}
