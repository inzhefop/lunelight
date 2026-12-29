#include "metal/context.h"
#include "test.h"

#include <cstring>

// The probe writes its sink only when the sum matches a magic value. Planting that value in one
// thread's range proves the kernel really reads there.
static uint32_t run_probe(const char* kernel, size_t planted_vector) {
    lune::MetalContext ctx;
    constexpr size_t kThreads = 64, kVectors = 256;
    id<MTLBuffer> src = ctx.buffer(kThreads * kVectors * 16, MTLResourceStorageModeShared, "src");
    id<MTLBuffer> sink = ctx.buffer(16, MTLResourceStorageModeShared, "sink");
    std::memset(src.contents, 0, src.length);
    static_cast<float*>(src.contents)[planted_vector * 4] = 1234.5f;
    static_cast<uint32_t*>(sink.contents)[0] = UINT32_MAX;

    id<MTLCommandBuffer> cb = [ctx.queue() commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ctx.pipeline(kernel)];
    [enc setBuffer:src offset:0 atIndex:0];
    [enc setBuffer:sink offset:0 atIndex:1];
    [enc dispatchThreads:MTLSizeMake(kThreads, 1, 1) threadsPerThreadgroup:MTLSizeMake(kThreads, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.error == nil);
    return static_cast<uint32_t*>(sink.contents)[0];
}

TEST(membw_contiguous_reads_own_block) {
    CHECK(run_probe("membw_contiguous", 5 * 256 + 17) == 5);
}

TEST(membw_interleaved_reads_own_lane) {
    // Vector 32 * 9 + 3 in the second simdgroup's block belongs to lane 3, so thread 32 + 3.
    CHECK(run_probe("membw_interleaved", 32 * 256 + 32 * 9 + 3) == 35);
}
