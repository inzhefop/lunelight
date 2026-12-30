#include "metal/context.h"
#include "test.h"

using namespace lune;

// The kernels rely on how the Neural Accelerators spread a result over the 32 lanes. Metal does not promise this layout, so a
// new macOS or chip could change it. Then every matmul would be wrong, and this test says why.
TEST(engine_lane_layout) {
    const MetalContext ctx;
    id<MTLBuffer> out = ctx.buffer(32 * 4, MTLResourceStorageModeShared, "layout");
    id<MTLCommandBuffer> cb = [ctx.queue() commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:ctx.pipeline("lane_layout")];
    [e setBuffer:out offset:0 atIndex:0];
    [e dispatchThreads:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.error == nil);
    for (int lane = 0; lane < 32; ++lane) CHECK(static_cast<const int*>(out.contents)[lane] == 0);
}
