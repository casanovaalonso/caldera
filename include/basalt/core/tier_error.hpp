// A failed transfer can leave a cache slot partially overwritten. Keep the
// first cause until the tier is destroyed, even when later cleanup succeeds.
#pragma once

#include "basalt/gpu/runtime.hpp"

#include <atomic>
#include <mutex>
#include <string>

namespace basalt::core {

class TierError {
public:
    void record(const std::string& reason) {
        std::call_once(first_, [&] {
            reason_ = reason.empty() ? "expert tier I/O failed" : reason;
            failed_.store(true, std::memory_order_release);
        });
    }

    bool gpu(cudaError_t result, const char* op) {
        if (result == cudaSuccess) return true;
        record(std::string("expert tier ") + op + ": " + cudaGetErrorString(result));
        return false;
    }

    bool failed() const { return failed_.load(std::memory_order_acquire); }
    bool failed(std::string& err) const {
        if (!failed()) return false;
        err = reason_;
        return true;
    }

private:
    std::once_flag first_;
    std::atomic<bool> failed_{false};
    std::string reason_;
};

}  // namespace basalt::core
