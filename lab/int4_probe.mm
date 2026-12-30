#import <Metal/Metal.h>
#include <cstdio>
int main() { @autoreleasepool {
    id<MTLDevice> d = MTLCreateSystemDefaultDevice(); NSError* e = nil;
    id<MTLLibrary> lib = [d newLibraryWithURL:[NSURL fileURLWithPath:@"build/lab/int4_probe.metallib"] error:&e];
    id<MTLCommandQueue> q = [d newCommandQueue];
    for (NSString* fn in @[@"k64", @"k32", @"k256", @"s64", @"idx"]) {
        id<MTLComputePipelineState> p = [d newComputePipelineStateWithFunction:[lib newFunctionWithName:fn] error:&e];
        if (!p) { printf("%s\n", e.localizedDescription.UTF8String); continue; }
        id<MTLBuffer> x = [d newBufferWithLength:16 * 256 * 2 options:0], w = [d newBufferWithLength:4096 options:0], y = [d newBufferWithLength:32 * 17 * 4 options:0];
        const int stride = [fn isEqual:@"s64"] ? 64 : 256;
        auto value = [](int o, int k) { return ((o * 5 + k * 3) % 16) - 8; };
        auto* wb = (uint8_t*)w.contents;
        for (int o = 0; o < 32; ++o) for (int k = 0; k < stride; ++k) wb[(o * stride + k) / 2] |= uint8_t((value(o, k) & 15) << (4 * (k & 1)));
        for (int r = 0; r < 16; ++r) ((__fp16*)x.contents)[r * 256 + r] = 1;  // row r selects input r
        id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> k = [cb computeCommandEncoder];
        [k setComputePipelineState:p]; [k setBuffer:x offset:0 atIndex:0]; [k setBuffer:w offset:0 atIndex:1]; [k setBuffer:y offset:0 atIndex:2];
        [k dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)]; [k endEncoding]; [cb commit]; [cb waitUntilCompleted];
        const float* f = (float*)y.contents; int bad = 0; for (int r = 0; r < 16; ++r) for (int o = 0; o < 32; ++o) bad += f[r * 32 + o] != value(o, r);
        printf("%s wrong %d of 512; row0 got", fn.UTF8String, bad); for (int o = 0; o < 6; ++o) printf(" %g(%d)", f[o], value(o, 0)); printf(" | row1 got"); for (int o = 0; o < 6; ++o) printf(" %g(%d)", f[32 + o], value(o, 1)); printf(" cap*1000+col*100+row of element 1:"); for (int i = 0; i < 4; ++i) printf(" %g", f[512+i]); puts("");
    }
}}
