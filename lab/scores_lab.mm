// Speed of the attention score and value kernels, sliding at 2K and global at 60K, several libraries in turns.
// Usage: build/lab/scores_lab METALLIB [METALLIB...]
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>
#include "engine_types.h"
int main(int argc, char** argv) { @autoreleasepool {
    id<MTLDevice> d = MTLCreateSystemDefaultDevice(); NSError* e = nil;
    id<MTLCommandQueue> q = [d newCommandQueue];
    const auto make = [&](size_t n, bool random) { id<MTLBuffer> b = [d newBufferWithLength:n options:0]; uint32_t s = 7; if (random) for (size_t i = 0; i < n / 4; ++i) ((uint32_t*)b.contents)[i] = (s = s * 1664525u + 1013904223u); else for (size_t i = 0; i < n / 4; ++i) ((float*)b.contents)[i] = 0.01f; return b; };
    constexpr int kLayers = 10;  // different KV per layer, so that nothing comes from the cache
    id<MTLBuffer> qb = make(1 << 22, true), kb = make(size_t(kLayers) << 25, true), vb = make(size_t(kLayers) << 27, true), qs = make(1 << 20, false), ks = make(size_t(kLayers) << 20, false), vs = make(size_t(kLayers) << 21, false);
    id<MTLBuffer> p = make(size_t(1) << 27, false), stats = make(1 << 24, false), weights = make(1 << 23, false), out = make(1 << 23, false), outs = make(1 << 20, false), factors = make(1 << 16, false);
    id<MTLBuffer> pass = [d newBufferWithLength:sizeof(PassArgs) options:0]; auto& P = *(PassArgs*)pass.contents;
    std::vector<id<MTLLibrary>> libs; std::vector<int> grouped;  // LIB+ : all query tiles of a chunk in one threadgroup
    for (int i = 1; i < argc; ++i) { libs.push_back([d newLibraryWithURL:[NSURL fileURLWithPath:@((grouped.push_back(std::string(argv[i]).back() == '+'), std::string(argv[i]).substr(0, std::string(argv[i]).find('+'))).c_str())] error:&e]); if (!libs.back()) return printf("%s\n", e.localizedDescription.UTF8String), 1; }
    for (const bool global : {false, true}) for (const int m : {16, 32}) for (const bool values : {false, true}) {
        const int base = global ? 60000 : 2000, rows = 16, per = global ? 8 : 2, kv = global ? 4 : 16, dim = global ? 512 : 256, cells = global ? 65536 : 4096;
        const int first = global ? 0 : (base - 1023) / 64, chunks = (base + rows + 63) / 64 - first;
        P.base = base, P.rows = rows, P.tree = 0; for (int r = 0; r < 64; ++r) P.depth[r] = r;
        const AttentionArgs a{kv, per, dim, global ? 128 : 256, cells, global ? 0 : 1024, 16, 1.0f, first, chunks, 0};
        const std::string fn = values ? "values_" + std::to_string(m) : std::string(global ? "scores_global_" : "scores_sliding_") + std::to_string(m);
        if (!std::all_of(libs.begin(), libs.end(), [&](id<MTLLibrary> l) { return [l.functionNames containsObject:@(fn.c_str())]; })) continue;
        std::vector<id<MTLComputePipelineState>> ps; std::vector<std::vector<double>> t(libs.size());
        for (auto lib : libs) { ps.push_back([d newComputePipelineStateWithFunction:[lib newFunctionWithName:@(fn.c_str())] error:&e]); if (!ps.back()) return printf("%s\n", e.localizedDescription.UTF8String), 1; }
        for (int it = 0; it < 15; ++it) for (size_t l = 0; l < libs.size(); ++l) {
            id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> k = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            [k setComputePipelineState:ps[l]];
            for (int i = 0; i < 4 * kLayers; ++i) {
                const size_t layer = size_t(i % kLayers); const int queries = per * 16, split = std::min(4, chunks);
                if (values) {
                    [k setBuffer:p offset:0 atIndex:0]; [k setBuffer:weights offset:0 atIndex:1]; [k setBuffer:vb offset:layer << 27 atIndex:2]; [k setBuffer:out offset:0 atIndex:3]; [k setBuffer:outs offset:0 atIndex:4]; [k setBytes:&a length:sizeof a atIndex:5]; [k setBuffer:pass offset:0 atIndex:6]; [k setBuffer:factors offset:0 atIndex:7];
                    [k setThreadgroupMemoryLength:split * 32 * m / 2 * 16 atIndex:0];
                    [k dispatchThreadgroups:MTLSizeMake(queries / m, dim / 64, kv) threadsPerThreadgroup:MTLSizeMake(32 * split, 1, 1)];
                } else {
                    [k setBuffer:qb offset:0 atIndex:0]; [k setBuffer:kb offset:layer << 25 atIndex:1]; [k setBuffer:vb offset:layer << 27 atIndex:2]; [k setBuffer:p offset:0 atIndex:3]; [k setBuffer:stats offset:0 atIndex:4]; [k setBytes:&a length:sizeof a atIndex:5]; [k setBuffer:pass offset:0 atIndex:6]; [k setBuffer:qs offset:0 atIndex:7]; [k setBuffer:ks offset:layer << 20 atIndex:8]; [k setBuffer:vs offset:layer << 21 atIndex:9];
                    const int g = grouped[l] ? queries / m : 1; [k dispatchThreadgroups:MTLSizeMake(queries / m / g, chunks, kv) threadsPerThreadgroup:MTLSizeMake(32 * g, 1, 1)];
                }
                [k memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            [k endEncoding]; [cb commit]; [cb waitUntilCompleted]; if (cb.error) printf("%s\n", cb.error.localizedDescription.UTF8String);
            if (it) t[l].push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e6 / (4 * kLayers));
        }
        printf("%-18s", fn.c_str()); if (values) printf(" %s", global ? "global " : "sliding"); else printf("        ");
        for (size_t l = 0; l < libs.size(); ++l) { std::sort(t[l].begin(), t[l].end()); printf("  %6.1f us (max threads %4lu)", t[l][7], (unsigned long)ps[l].maxTotalThreadsPerThreadgroup); }
        printf("\n");
    }
    // Global values in parts: M, simdgroups per threadgroup, parts.
    id<MTLBuffer> parts = make(1 << 26, false);
    const int base = 60000, chunks = (base + 16 + 63) / 64;
    P.base = base, P.rows = 16;
    const AttentionArgs a{4, 8, 512, 128, 65536, 0, 16, 1.0f, 0, chunks, 0};
    struct Way { int m, group, count; };
    const std::vector<Way> ways = {{0, 0, 0}, {16, 4, 16}, {16, 8, 16}, {16, 4, 32}, {16, 8, 32}, {16, 8, 64}, {16, 4, 24}, {16, 2, 16}, {16, 1, 16}};
    std::vector<std::vector<double>> t(ways.size());
    for (int it = 0; it < 12; ++it) for (size_t w = 0; w < ways.size(); ++w) {
        const Way way = ways[w]; const int m = way.m ? way.m : 16;
        id<MTLComputePipelineState> ps = [d newComputePipelineStateWithFunction:[libs.back() newFunctionWithName:@((std::string(way.m ? "values_part_" : "values_") + std::to_string(m)).c_str())] error:&e];
        id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> k = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        [k setComputePipelineState:ps];
        for (int i = 0; i < 2 * kLayers; ++i) {
            [k setBuffer:p offset:0 atIndex:0]; [k setBuffer:weights offset:0 atIndex:1]; [k setBuffer:vb offset:size_t(i % kLayers) << 27 atIndex:2]; [k setBuffer:way.m ? parts : out offset:0 atIndex:3]; [k setBuffer:outs offset:0 atIndex:4]; [k setBytes:&a length:sizeof a atIndex:5]; [k setBuffer:pass offset:0 atIndex:6]; [k setBuffer:factors offset:0 atIndex:7]; [k setBytes:&way.count length:4 atIndex:8];
            if (way.m) [k dispatchThreadgroups:MTLSizeMake(128 / m / way.group, 8 * way.count, 4) threadsPerThreadgroup:MTLSizeMake(32 * way.group, 1, 1)];
            else { [k setThreadgroupMemoryLength:4 * 32 * m / 2 * 16 atIndex:0]; [k dispatchThreadgroups:MTLSizeMake(128 / m, 8, 4) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)]; }
            [k memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        [k endEncoding]; [cb commit]; [cb waitUntilCompleted]; if (cb.error) printf("%s\n", cb.error.localizedDescription.UTF8String);
        if (it) t[w].push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e6 / (2 * kLayers));
    }
    for (size_t w = 0; w < ways.size(); ++w) { std::sort(t[w].begin(), t[w].end()); printf("global values, M %2d, %d simdgroups share, %2d parts: %6.1f us\n", ways[w].m, ways[w].group, ways[w].count, t[w][5]); }
}}
