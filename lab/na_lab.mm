#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
struct Args { int in, out, rows; };
int main() { @autoreleasepool {
    id<MTLDevice> d = MTLCreateSystemDefaultDevice(); NSError* e = nil;
    id<MTLLibrary> lib = [d newLibraryWithURL:[NSURL fileURLWithPath:@"build/lab/na_lab.metallib"] error:&e];
    id<MTLCommandQueue> q = [d newCommandQueue]; const int in = 5376, out = 21504, copies = 60;
    const size_t one = size_t(out) * in / 64 * 50; id<MTLBuffer> w = [d newBufferWithLength:one * copies options:MTLResourceStorageModeShared];
    arc4random_buf(w.contents, one); for (int i = 1; i < copies; ++i) memcpy((char*)w.contents + one * i, w.contents, one); { auto* v = (char*)w.contents; for (size_t i = 0; i < w.length; i += 4096) v[i] ^= char(i >> 12); }
    id<MTLBuffer> x = [d newBufferWithLength:128 * in options:0], sums = [d newBufferWithLength:128 * in options:0], y = [d newBufferWithLength:size_t(64) * out * 4 options:0];
    id<MTLResidencySet> rs = [d newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&e]; [rs addAllocation:w]; [rs commit]; [rs requestResidency]; [q addResidencySet:rs];
    printf("%lu MB of weights, %.1f ms at 593 GB/s\n", (unsigned long)(w.length >> 20), w.length / 593e6);
    for (NSString* fn in [lib.functionNames sortedArrayUsingSelector:@selector(localizedStandardCompare:)]) {
        id<MTLComputePipelineState> p = [d newComputePipelineStateWithFunction:[lib newFunctionWithName:fn] error:&e];
        if (!p) { printf("%s: %s\n", fn.UTF8String, e.localizedDescription.UTF8String); continue; }
        const double bytes = double(in) * out * copies * ([fn hasPrefix:@"b4"] ? 34 : 50) / 64; NSArray* parts = [fn componentsSeparatedByString:@"_"]; const int M = [parts[parts.count - 3] intValue], N = [parts[parts.count - 2] intValue]; Args a{in, out, M}; std::vector<double> t;
        for (int nsg : {1, 2, 4}) { t.clear(); for (int it = 0; it < 4; ++it) {
            id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> k = [cb computeCommandEncoder];
            [k setComputePipelineState:p]; [k setBuffer:x offset:0 atIndex:0]; [k setBuffer:y offset:0 atIndex:2]; [k setBuffer:sums offset:0 atIndex:3]; [k setBytes:&a length:sizeof a atIndex:4];
            for (int i = 0; i < copies; ++i) { [k setBuffer:w offset:one * i atIndex:1]; [k dispatchThreadgroups:MTLSizeMake((out / N + nsg - 1) / nsg, 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * nsg, 1, 1)]; }
            [k endEncoding]; [cb commit]; [cb waitUntilCompleted]; t.push_back(cb.GPUEndTime - cb.GPUStartTime);
        }
        std::sort(t.begin(), t.end()); printf("%-28s nsg %2d %6.1f ms  %5.1f TMAC/s  %4.0f GB/s\n", fn.UTF8String, nsg, t[1] * 1e3, double(in) * out * copies * M / t[1] / 1e12, bytes / t[1] / 1e9); }
    }
}}
