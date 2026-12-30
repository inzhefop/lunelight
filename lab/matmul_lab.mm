#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
struct Args { int in, out, rows; };
int main(int argc, char** argv) { @autoreleasepool {
    const int copies = argc > 1 ? atoi(argv[1]) : 40;
    id<MTLDevice> d = MTLCreateSystemDefaultDevice(); NSError* e = nil;
    id<MTLLibrary> lib = [d newLibraryWithURL:[NSURL fileURLWithPath:@"build/lab/matmul_lab.metallib"] error:&e];
    if (!lib) return printf("%s\n", e.localizedDescription.UTF8String), 1;
    id<MTLCommandQueue> q = [d newCommandQueue];
    const int in = 5376, out = 21504, ng = in / 64;
    const size_t one = size_t(out / 32) * (ng / 4) * 4608;
    id<MTLBuffer> w = [d newBufferWithLength:one * copies options:MTLResourceStorageModeShared];
    std::mt19937 rng(1); std::vector<float> dense(size_t(in) * 32);  // dense copy of panel 5
    auto* wb = (uint8_t*)w.contents;
    for (size_t i = 0; i < one / 4; ++i) ((uint32_t*)wb)[i] = rng();
    for (size_t b = 0; b < one; b += 4608) { auto* s = (__fp16*)(wb + b + 4096); for (int g = 0; g < 4; ++g) for (int i = 0; i < 32; ++i) { s[g * 64 + i] = 0.01f * (1 + (i + g) % 7); s[g * 64 + 32 + i] = 0.003f * ((i + g) % 5); } }
    for (int c = 1; c < copies; ++c) memcpy(wb + one * c, wb, one);
    for (int o = 0; o < 32; ++o) for (int k = 0; k < in; ++k) { const uint8_t* b = wb + (size_t(5) * (ng / 4) + k / 256) * 4608; auto* s = (__fp16*)(b + 4096) + k / 64 % 4 * 64;
        const int i = o * 256 + k % 256; int v = (b[i / 2] >> (4 * (i & 1))) & 15; if (v > 7) v -= 16; dense[size_t(o) * in + k] = v * s[o] + s[32 + o]; }
    id<MTLBuffer> x = [d newBufferWithLength:32 * in * 2 options:0], sums = [d newBufferWithLength:32 * ng * 4 options:0], y = [d newBufferWithLength:size_t(32) * out * 4 options:0];
    auto* xf = (__fp16*)x.contents; std::normal_distribution<float> n;
    for (int i = 0; i < 32 * in; ++i) xf[i] = n(rng);
    for (int r = 0; r < 32; ++r) for (int g = 0; g < ng; ++g) { float t = 0; for (int k = 0; k < 64; ++k) t += xf[r * in + g * 64 + k]; ((float*)sums.contents)[r * ng + g] = t; }
    MTLResidencySetDescriptor* rd = [MTLResidencySetDescriptor new]; id<MTLResidencySet> rs = [d newResidencySetWithDescriptor:rd error:&e];
    [rs addAllocation:w]; [rs commit]; [rs requestResidency]; [q addResidencySet:rs];
    struct Case { const char* fn; int rows; int nsg; };
    for (Case c : {Case{"lab_vec_1", 1, 4}, {"lab_vec_1", 1, 8}, {"lab_vec_2", 2, 4}, {"lab_vec_4", 4, 4}, {"lab_simd", 8, 1}, {"lab_simd", 8, 4}, {"lab_na_8", 8, 1}, {"lab_na_8", 8, 4}, {"lab_na_8", 8, 8}, {"lab_na_16", 16, 4}, {"lab_na_32", 32, 4}}) {
        id<MTLComputePipelineState> p = [d newComputePipelineStateWithFunction:[lib newFunctionWithName:@(c.fn)] error:&e];
        if (!p) { printf("%s: %s\n", c.fn, e.localizedDescription.UTF8String); continue; }
        std::vector<double> t; Args a{in, out, c.rows};
        for (int it = 0; it < 5; ++it) {
            id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> k = [cb computeCommandEncoder];
            [k setComputePipelineState:p]; [k setBuffer:x offset:0 atIndex:0]; [k setBuffer:y offset:0 atIndex:2]; [k setBuffer:sums offset:0 atIndex:3]; [k setBytes:&a length:sizeof a atIndex:4];
            if (c.fn[4] == 's') [k setThreadgroupMemoryLength:c.nsg * 4096 atIndex:0];
            for (int i = 0; i < copies; ++i) { [k setBuffer:w offset:one * i atIndex:1]; [k dispatchThreadgroups:MTLSizeMake((out / 32 + c.nsg - 1) / c.nsg, 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * c.nsg, 1, 1)]; }
            [k endEncoding]; [cb commit]; [cb waitUntilCompleted]; if (cb.error) printf("%s\n", cb.error.localizedDescription.UTF8String);
            t.push_back(cb.GPUEndTime - cb.GPUStartTime);
        }
        std::sort(t.begin(), t.end()); double err = 0, ref = 0; const float* yf = (float*)y.contents;
        for (int r = 0; r < c.rows; ++r) for (int o = 0; o < 32; ++o) { double s = 0; for (int k = 0; k < in; ++k) s += dense[size_t(o) * in + k] * double(xf[r * in + k]); const double g = yf[size_t(r) * out + 160 + o]; err += (g - s) * (g - s); ref += s * s; }
        printf("%-10s rows %2d nsg %d  %7.2f ms  %5.0f GB/s  err %.1e  maxthreads %lu\n", c.fn, c.rows, c.nsg, t[2] * 1e3, one * copies / t[2] / 1e9, sqrt(err / ref), (unsigned long)p.maxTotalThreadsPerThreadgroup);
    }
}}
