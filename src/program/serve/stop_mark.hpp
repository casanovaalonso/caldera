// src/program/serve/stop_mark.hpp - which queued command lines a STOP came after (header-only, CPU).
//
// The input thread queues the lines, the command thread takes them. A STOP ends the request that came before it, also
// one still queued because the engine is busy between requests; a request sent after the STOP runs. The caller holds
// the queue's lock around every call.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::program::serve {

class StopMark {
public:
    /// A STOP arrived: every line queued now came before it.
    void stop() { after_ = 0; }
    /// A line was queued.
    void queued() {
        if (after_ >= 0) ++after_;
    }
    /// Whether the front line of a queue of `lines` came before the last STOP. Called once as the line is taken.
    bool take(size_t lines) {
        const bool before = after_ >= 0 && lines > (size_t) after_;
        if (!before) after_ = -1;
        return before;
    }

private:
    int64_t after_ = -1;   // the lines queued since the last STOP; -1: no queued line came before one
};

}  // namespace basalt::program::serve
