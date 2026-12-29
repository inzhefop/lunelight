#pragma once
#import <Metal/Metal.h>
#include <string>

namespace lune {

// Owns the device, one queue and the precompiled shader library.
// Setup errors are fatal: the engine cannot run without its GPU.
class MetalContext {
public:
    MetalContext();

    id<MTLDevice> device() const { return device_; }
    id<MTLCommandQueue> queue() const { return queue_; }

    id<MTLComputePipelineState> pipeline(const std::string& function,
                                         MTLFunctionConstantValues* constants = nil) const;
    id<MTLBuffer> buffer(size_t bytes, MTLResourceOptions options, const char* label) const;

private:
    id<MTLDevice> device_;
    id<MTLCommandQueue> queue_;
    id<MTLLibrary> library_;
};

[[noreturn]] void fatal(const char* what, NSError* error = nil);

}  // namespace lune
