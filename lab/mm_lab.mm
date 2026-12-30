// Speed of the engine's matrix kernels with weights from memory and from the chip's cache.
// Usage: mm_lab METALLIB [METALLIB...]   Several libraries are measured in turns. (4 GB; build with lab/build.sh-style flags)
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <map>
#include <string>
#include <vector>
#include "engine_types.h"
int main(int argc, char** argv) { @autoreleasepool {
    id<MTLDevice> d = MTLCreateSystemDefaultDevice(); NSError* e = nil;
    id<MTLCommandQueue> q = [d newCommandQueue];
    const size_t all = size_t(4) << 30;
    id<MTLBuffer> w = [d newBufferWithLength:all options:0], x = [d newBufferWithLength:64 * 21504 options:0], xs = [d newBufferWithLength:64 * 512 * 4 options:0];
    id<MTLBuffer> y = [d newBufferWithLength:size_t(64) * 262144 * 4 options:0], ys = [d newBufferWithLength:64 * 512 * 4 options:0], pass = [d newBufferWithLength:sizeof(PassArgs) options:0];
    uint32_t seed = 1; for (size_t i = 0; i < all / 4; ++i) ((uint32_t*)w.contents)[i] = (seed = seed * 1664525u + 1013904223u) & 0xBFFFBFFF;
    memset(x.contents, 3, x.length); for (int i = 0; i < 64 * 512; ++i) ((float*)xs.contents)[i] = 0.01f;
    ((PassArgs*)pass.contents)->rows = 16;
    MTLResidencySetDescriptor* rd = [MTLResidencySetDescriptor new]; id<MTLResidencySet> rs = [d newResidencySetWithDescriptor:rd error:&e];
    for (id<MTLBuffer> b : {w, x, y}) [rs addAllocation:b]; [rs commit]; [rs requestResidency]; [q addResidencySet:rs];
    struct Case { const char* fn; int in, out, bits, split; };
    const std::vector<Case> cases = {{"mm_16_4", 5376, 8192, 4, 4}, {"mm_16_6", 5376, 8192, 6, 4}, {"mm_16_0", 5376, 8192, 0, 4}, {"mm_16_4", 21504, 5376, 4, 4}, {"mm_16_0", 21504, 5376, 0, 4}, {"mm_16_4", 8192, 5376, 4, 4}, {"geglu_16_4", 5376, 21504, 4, 4}, {"geglu_16_6", 5376, 21504, 6, 4}, {"mm_16_6", 5376, 262144, 6, 1}};
    std::vector<id<MTLLibrary>> libs;
    for (int i = 1; i < argc; ++i) { libs.push_back([d newLibraryWithURL:[NSURL fileURLWithPath:@(argv[i])] error:&e]); if (!libs.back()) return printf("%s\n", e.localizedDescription.UTF8String), 1; }
    for (const Case& c : cases) {
        const bool geglu = c.fn[0] == 'g';
        const int groups = c.in / 64, coarse = c.bits == 0 ? groups * 3 / 4 : 0;
        const size_t panel = c.bits == 0 ? size_t(coarse) * 1088 + size_t(groups - coarse) * 1600 : size_t(groups) * (c.bits * 8 + 2) * 32, one = panel * (c.out / 32) * (geglu ? 2 : 1);
        for (const bool cached : {false}) {
            // Cached: 6 MB of panels again and again.
            const int panels = cached ? std::max(4, int((6 << 20) / panel / (geglu ? 2 : 1) / 4 * 4)) : c.out / 32;
            const size_t bytes = panel * panels * (geglu ? 2 : 1);
            const int times = int(std::min<size_t>((size_t(3) << 30) / bytes, 400));
            std::vector<std::vector<double>> t(libs.size());
            std::vector<id<MTLComputePipelineState>> ps;
            for (auto lib : libs) { ps.push_back([d newComputePipelineStateWithFunction:[lib newFunctionWithName:@(c.fn)] error:&e]); if (!ps.back()) return printf("%s\n", e.localizedDescription.UTF8String), 1; }
            for (int it = 0; it < 7; ++it) for (size_t l = 0; l < libs.size(); ++l) {
                id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> k = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                [k setComputePipelineState:ps[l]];
                for (int i = 0; i < times; ++i) {
                    const size_t at = cached ? 0 : size_t(i) * one % (all - one) / 16384 * 16384;
                    const MatmulArgs a{c.in, c.out, coarse, 0};
                    [k setBuffer:x offset:0 atIndex:0]; [k setBuffer:xs offset:0 atIndex:1]; [k setBuffer:w offset:at atIndex:2]; [k setBytes:&a length:sizeof a atIndex:4]; [k setBuffer:pass offset:0 atIndex:5];
                    if (geglu) { [k setBuffer:w offset:at + bytes / 2 atIndex:3]; [k setBuffer:y offset:0 atIndex:6]; [k setBuffer:ys offset:0 atIndex:7]; [k setThreadgroupMemoryLength:4 * 32 * 4 * 16 + 128 atIndex:0]; [k dispatchThreadgroups:MTLSizeMake(panels / 2, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)]; }
                    else { [k setBuffer:y offset:0 atIndex:3]; [k setThreadgroupMemoryLength:c.split * 32 * 4 * 16 atIndex:0]; [k dispatchThreadgroups:MTLSizeMake(panels, 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * c.split, 1, 1)]; }
                    [k memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
                [k endEncoding]; [cb commit]; [cb waitUntilCompleted]; if (cb.error) printf("%s\n", cb.error.localizedDescription.UTF8String);
                t[l].push_back(cb.GPUEndTime - cb.GPUStartTime);
            }
            printf("%-11s %5d x %6d %s %6.1f MB:", c.fn, c.in, c.out, cached ? "cache " : "memory", double(bytes) / 1e6);
            for (auto& v : t) { std::sort(v.begin(), v.end()); printf("  %5.0f GB/s", double(bytes) * times / v[3] / 1e9); }
            printf("\n");
        }
    }
}}
