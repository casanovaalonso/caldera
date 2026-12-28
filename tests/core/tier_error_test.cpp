// Inject synchronous errors without allocating device memory or launching work.
#include "basalt/core/tier_error.hpp"

#include <string>
#include <thread>

int main() {
    using basalt::core::TierError;
    TierError transfer;
    std::string err;
    if (!transfer.gpu(cudaSuccess, "seed") || transfer.failed(err)) return 1;
    if (transfer.gpu(cudaErrorMemoryAllocation, "promotion copy")) return 2;
    if (!transfer.failed(err) || err.find("promotion copy") == std::string::npos) return 3;
    const auto cause = err;
    transfer.gpu(cudaErrorInvalidValue, "event");
    transfer.gpu(cudaSuccess, "cleanup");
    if (!transfer.failed(err) || err != cause) return 4;

    TierError read;
    std::thread worker([&] { read.record("truncated file"); });
    worker.join();
    read.record("subsequent fence");
    if (!read.failed(err) || err != "truncated file") return 5;
    TierError replacement;
    if (replacement.failed()) return 6;
    replacement.record("");
    if (!replacement.failed(err) || err.empty()) return 7;
    return 0;
}
