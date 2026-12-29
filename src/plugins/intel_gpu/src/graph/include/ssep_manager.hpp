// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "intel_gpu/runtime/dispatch_tap.hpp"
#include "intel_gpu/runtime/event.hpp"
#include "intel_gpu/runtime/layout.hpp"
#include "intel_gpu/runtime/memory.hpp"

#include <chrono>
#include <cstddef>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace ov::intel_gpu {
class VariableStateBase;
}  // namespace ov::intel_gpu

namespace cldnn {

struct network;
class primitive_inst;

struct ssep_stats {
    size_t steps = 0;               // executions of the network
    size_t replays = 0;             // steps served by a plan
    size_t normal_steps = 0;        // steps on the normal path (including captures)
    size_t captures = 0;            // normal steps with the tap installed
    size_t capture_failures = 0;    // captures that cannot be replayed
    size_t capture_mismatches = 0;  // two consecutive captures that differ
    size_t arms = 0;                // plans armed
    size_t single_capture_arms = 0;  // arms from one capture that matches the previous plan up to memory bindings
    size_t misses_epoch = 0;        // armed plan invalidated by a structural change
    size_t misses_key = 0;          // input/output/variable bindings or layouts differ from the plan
    size_t misses_probe = 0;        // host-read bytes changed
    size_t misses_compilation = 0;  // async compilation finished since the plan was armed
    size_t shadow_checks = 0;
    size_t shadow_mismatches = 0;
    double replay_host_us = 0;
    double normal_host_us = 0;
    double capture_host_us = 0;
    double arm_host_us = 0;
};

/// Steady-State Execution Plan (SSEP) of one network, design doc sections 5 and 6 (Phase 1: plans are replayed verbatim,
/// the dirty set D is empty).
///
/// A normal step runs with a dispatch_tap on the stream that records what is actually enqueued. When two consecutive
/// captured steps have the same bindings and enqueue the same commands, the second one is armed as a plan: later steps
/// with the same bindings skip prepare_primitive()/execute() of every primitive and replay the plan instead. Anything
/// that may change what a step enqueues (input/output/variable bindings or layouts, host-read bytes, an external
/// rebinding, async compilation finishing) makes the step take the normal path, which is captured again.
class ssep_manager {
public:
    explicit ssep_manager(network& net);
    ~ssep_manager();

    /// Whether `net` can use SSEP with its configuration
    static bool is_supported(const network& net, std::string& why);

    /// At the top of network::execute_impl(): replays the armed plan if it is valid for this step
    bool try_replay(const std::vector<event::ptr>& deps);
    /// Normal path, before the primitives run. Returns true when this step is captured.
    bool begin_step();
    void on_prepare(const primitive_inst& inst);
    void on_execute(primitive_inst& inst);
    void end_step(bool succeeded);
    /// Bindings or the internal structure of the network changed outside of a step: a plan must not be replayed
    void invalidate(const char* reason);

    const ssep_stats& get_stats() const {
        return _stats;
    }
    bool is_armed() const {
        return _plan != nullptr;
    }

private:
    struct binding {
        const void* owner = nullptr;
        std::vector<memory::ptr> mems;
        std::vector<layout> layouts;
        bool is_set = false;
    };
    struct step_key {
        std::vector<binding> inputs;
        std::vector<binding> outputs;
        std::vector<binding> variables;
    };
    using clock = std::chrono::steady_clock;

    step_key make_key() const;
    bool same_key(const step_key& a, const step_key& b, std::string& why) const;
    void drop_plan();
    void retire(step_capture::ptr plan);
    void capture_unusable(const std::string& reason);
    void log(int level, const std::string& msg) const;
    double elapsed_us() const;
    size_t pending_compilations() const;

    network& _net;
    int _mode;
    int _verbose;
    int _shadow_period;
    bool _disabled = false;

    // Bumped by invalidate()
    uint64_t _epoch = 0;
    std::string _last_invalidation;

    std::unique_ptr<step_recorder> _recorder;
    bool _capturing = false;
    bool _shadow_step = false;
    uint64_t _capture_epoch = 0;
    clock::time_point _step_start;

    // Previous capture (A), compared with the next one
    step_capture::ptr _prev;
    step_key _prev_key;
    uint64_t _prev_epoch = 0;

    // Armed plan (B)
    step_capture::ptr _plan;
    step_key _plan_key;
    uint64_t _plan_epoch = 0;
    bool _plan_while_compiling = false;
    size_t _replays_since_shadow = 0;

    // A plan that is not replayed anymore: its private kernels are taken over by the next armed plan
    step_capture::ptr _retired;
    // Plans whose last replay may still read their host bytes
    std::vector<step_capture::ptr> _zombies;

    size_t _consecutive_unusable = 0;
    size_t _backoff = 0;
    std::map<std::string, size_t> _reasons;

    ssep_stats _stats;
};

}  // namespace cldnn
