#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <vector>
int main() {
    id<MTLDevice> d = MTLCreateSystemDefaultDevice(); NSError* e = nil;
    id<MTLLibrary> lib = [d newLibraryWithURL:[NSURL fileURLWithPath:@"build/lab/kv_lab.metallib"] error:&e];
    id<MTLCommandQueue> q = [d newCommandQueue];
    const int queries = 128; struct { int queries, keys; } a{queries, 65536};
    id<MTLBuffer> Q = [d newBufferWithLength:64 << 20 options:0], K = [d newBufferWithLength:size_t(a.keys) * 512 * 2 options:0], P = [d newBufferWithLength:size_t(a.keys) * queries * 2 options:0], O = [d newBufferWithLength:64 << 20 options:0];
    for (NSString* n in [lib.functionNames sortedArrayUsingSelector:@selector(compare:)]) {
        id<MTLComputePipelineState> s = [d newComputePipelineStateWithFunction:[lib newFunctionWithName:n] error:&e];
        if (!s) { printf("%s: %s\n", n.UTF8String, e.localizedDescription.UTF8String); continue; }
        int M = 32, N = 32, D = 512; const bool scores = [n hasPrefix:@"s_"];
        if (scores) sscanf(n.UTF8String + 7, "%dx%dx%d", &M, &N, &D);
        std::vector<double> t;
        for (int i = 0; i < 12; ++i) {
            id<MTLCommandBuffer> c = [q commandBuffer]; id<MTLComputeCommandEncoder> x = [c computeCommandEncoder];
            [x setComputePipelineState:s]; [x setBuffer:scores ? Q : P offset:0 atIndex:0]; [x setBuffer:K offset:0 atIndex:1]; [x setBuffer:scores ? P : O offset:0 atIndex:2]; [x setBytes:&a length:sizeof a atIndex:3];
            if (scores) [x dispatchThreadgroups:MTLSizeMake(queries / M, a.keys / N, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            else [x dispatchThreadgroups:MTLSizeMake(queries / M, 8, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [x endEncoding]; [c commit]; [c waitUntilCompleted]; t.push_back((c.GPUEndTime - c.GPUStartTime) * 1e3);
        }
        std::sort(t.begin(), t.end());
        printf("%-20s best %6.2f ms  median %6.2f ms  %5.1f TMAC/s\n", n.UTF8String, t[0], t[6], double(queries) * a.keys * D / t[0] / 1e9);
    }
}
