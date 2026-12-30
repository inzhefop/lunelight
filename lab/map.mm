#import <Metal/Metal.h>
#include <cstdio>
#include <initializer_list>
int main() { @autoreleasepool { id<MTLDevice> d = MTLCreateSystemDefaultDevice(); NSError* e = nil;
    id<MTLLibrary> lib = [d newLibraryWithURL:[NSURL fileURLWithPath:@"build/lab/map.metallib"] error:&e]; id<MTLCommandQueue> q = [d newCommandQueue];
    id<MTLBuffer> b = [d newBufferWithLength:65536 options:0];
    for (NSString* fn in lib.functionNames) { id<MTLComputePipelineState> p = [d newComputePipelineStateWithFunction:[lib newFunctionWithName:fn] error:&e];
        id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> k = [cb computeCommandEncoder]; [k setComputePipelineState:p]; for (int i = 0; i < 3; ++i) [k setBuffer:b offset:0 atIndex:i];
        [k dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)]; [k endEncoding]; [cb commit]; [cb waitUntilCompleted];
        const int* y = (int*)b.contents; printf("%s cap %d (row*1000+col)\n", fn.UTF8String, y[0]);
        for (int t : {0, 1, 2, 8, 31}) { printf("  lane %2d:", t); for (int i = 0; i < y[0] && i < 40; ++i) printf(" %d", y[1 + t * 128 + i]); puts(""); } } }}
