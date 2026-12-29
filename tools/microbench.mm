// GPU micro-benchmarks. Usage: lune-microbench
#include "metal/context.h"

#include <algorithm>
#include <cstdio>
#include <vector>

namespace {

double read_gbps(const lune::MetalContext& ctx, const char* kernel, id<MTLBuffer> src, id<MTLBuffer> sink) {
    constexpr size_t kBytesPerThread = 256 * 16;
    id<MTLComputePipelineState> pso = ctx.pipeline(kernel);
    std::vector<double> rates;
    for (int i = 0; i < 9; ++i) {
        id<MTLCommandBuffer> cb = [ctx.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:src offset:0 atIndex:0];
        [enc setBuffer:sink offset:0 atIndex:1];
        [enc dispatchThreads:MTLSizeMake(src.length / kBytesPerThread, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) lune::fatal(kernel, cb.error);
        rates.push_back(double(src.length) / 1e9 / (cb.GPUEndTime - cb.GPUStartTime));
    }
    std::sort(rates.begin(), rates.end());
    return rates[rates.size() / 2];
}

}  // namespace

int main() {
    @autoreleasepool {
        lune::MetalContext ctx;
        // Much larger than any cache, small enough to run beside other apps.
        id<MTLBuffer> src = ctx.buffer(size_t(4) << 30, MTLResourceStorageModePrivate, "membw.src");
        id<MTLBuffer> sink = ctx.buffer(16, MTLResourceStorageModeShared, "membw.sink");
        id<MTLCommandBuffer> cb = [ctx.queue() commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit fillBuffer:src range:NSMakeRange(0, src.length) value:7];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        std::printf("%-28s %6.0f GB/s\n", "read, contiguous", read_gbps(ctx, "membw_contiguous", src, sink));
        std::printf("%-28s %6.0f GB/s\n", "read, simd-interleaved", read_gbps(ctx, "membw_interleaved", src, sink));
    }
}
