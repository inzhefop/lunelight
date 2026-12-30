#include "metal/context.h"

#include <cstdio>
#include <cstdlib>

namespace lune {

void fatal(const char* what, NSError* error) {
    std::fprintf(stderr, "fatal: %s%s%s\n", what, error ? ": " : "",
                 error ? error.localizedDescription.UTF8String : "");
    std::exit(1);
}

MetalContext::MetalContext() {
    device_ = MTLCreateSystemDefaultDevice();
    if (!device_) fatal("no Metal device");
    if (![device_ supportsFamily:MTLGPUFamilyApple10]) fatal("Lunelight needs an M5-generation GPU");
    queue_ = [device_ newCommandQueue];

    NSError* error = nil;
    // LUNE_METALLIB lets a long run keep its own copy while the build folder changes.
    const char* other = std::getenv("LUNE_METALLIB");
    NSURL* url = [NSURL fileURLWithPath:other ? @(other) : @LUNE_METALLIB_PATH];
    library_ = [device_ newLibraryWithURL:url error:&error];
    if (!library_) fatal("cannot load lunelight.metallib", error);
}

id<MTLComputePipelineState> MetalContext::pipeline(const std::string& function,
                                                   MTLFunctionConstantValues* constants) const {
    NSError* error = nil;
    NSString* name = @(function.c_str());
    id<MTLFunction> fn = constants ? [library_ newFunctionWithName:name constantValues:constants error:&error]
                                   : [library_ newFunctionWithName:name];
    if (!fn) fatal(("cannot find kernel " + function).c_str(), error);
    id<MTLComputePipelineState> state = [device_ newComputePipelineStateWithFunction:fn error:&error];
    if (!state) fatal(("cannot build pipeline " + function).c_str(), error);
    return state;
}

id<MTLBuffer> MetalContext::buffer(size_t bytes, MTLResourceOptions options, const char* label) const {
    id<MTLBuffer> b = [device_ newBufferWithLength:bytes options:options];
    if (!b) fatal((std::string("cannot allocate buffer ") + label).c_str());
    b.label = @(label);
    return b;
}

}  // namespace lune
