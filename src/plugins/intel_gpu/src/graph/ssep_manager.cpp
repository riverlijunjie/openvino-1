// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "ssep_manager.hpp"

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <sstream>

#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/plugin/variable_state.hpp"
#include "intel_gpu/runtime/compilation_context.hpp"
#include "primitive_inst.h"

namespace cldnn {

namespace {
// Steps without a plan before captures are skipped for a while, see capture_unusable()
constexpr size_t unusable_captures_before_backoff = 4;
constexpr size_t max_backoff_steps = 256;

std::string short_reason(const std::string& reason) {
    constexpr size_t max_len = 160;
    return reason.size() > max_len ? reason.substr(0, max_len) + "..." : reason;
}
}  // namespace

bool ssep_manager::is_supported(const network& net, std::string& why) {
    const auto& config = net.get_config();
    if (config.get_ssep() <= 0) {
        why = "disabled";
        return false;
    }
    if (net.is_internal()) {
        why = "internal network";
        return false;
    }
    const auto& stream = net.get_stream();
    if (stream.get_queue_type() != QueueTypes::in_order || stream.get_sync_method() != SyncMethods::none) {
        why = "requires an in-order queue without event synchronization";
        return false;
    }
    if (config.get_enable_profiling()) {
        why = "profiling is enabled";
        return false;
    }
    if (config.get_record_replay()) {
        why = "record and replay is enabled";
        return false;
    }
#ifdef GPU_DEBUG_CONFIG
    if (!config.get_dump_tensors_path().empty() || !config.get_dump_profiling_data_path().empty() || config.get_host_time_profiling() ||
        ExecutionConfig::get_finish_after_enqueue()) {
        why = "a debug feature that synchronizes or dumps per primitive is enabled";
        return false;
    }
#endif
    return true;
}

ssep_manager::ssep_manager(network& net)
    : _net(net),
      _mode(net.get_config().get_ssep()),
      _verbose(net.get_config().get_ssep_verbose()),
      _shadow_period(net.get_config().get_ssep_shadow_period()) {
    log(1, "enabled (mode " + std::to_string(_mode) + ")");
}

ssep_manager::~ssep_manager() {
    if (_verbose >= 1 && _stats.steps > 0) {
        std::ostringstream ss;
        const auto avg = [](double total, size_t n) {
            return n ? total / static_cast<double>(n) : 0.0;
        };
        ss << std::fixed << std::setprecision(1) << "summary: steps=" << _stats.steps << " replays=" << _stats.replays << " ("
           << (100.0 * static_cast<double>(_stats.replays) / static_cast<double>(_stats.steps)) << "%)"
           << " normal=" << _stats.normal_steps << " captures=" << _stats.captures << " arms=" << _stats.arms << " (single-capture "
           << _stats.single_capture_arms << ")"
           << " failures=" << _stats.capture_failures << " mismatches=" << _stats.capture_mismatches << " misses(epoch=" << _stats.misses_epoch
           << " key=" << _stats.misses_key << " probe=" << _stats.misses_probe << " compilation=" << _stats.misses_compilation << ")"
           << " shadow=" << _stats.shadow_checks << "/" << _stats.shadow_mismatches << " host_us/step(replay=" << avg(_stats.replay_host_us, _stats.replays)
           << " normal=" << avg(_stats.normal_host_us, _stats.normal_steps - std::min(_stats.normal_steps, _stats.captures))
           << " capture=" << avg(_stats.capture_host_us, _stats.captures) << " arm=" << avg(_stats.arm_host_us, _stats.arms) << ")";
        log(1, ss.str());
        for (const auto& r : _reasons) {
            log(1, "  " + std::to_string(r.second) + "x " + r.first);
        }
    }
    if (_capturing) {
        _net.get_stream().set_dispatch_tap(nullptr);
    }
}

void ssep_manager::log(int level, const std::string& msg) const {
    if (_verbose >= level) {
        std::cout << "[SSEP] net " << _net.get_id() << ": " << msg << std::endl;
    }
}

double ssep_manager::elapsed_us() const {
    return std::chrono::duration<double, std::micro>(clock::now() - _step_start).count();
}

size_t ssep_manager::pending_compilations() const {
    auto program = _net.get_program();
    if (!program) {
        return 0;
    }
    auto ctx = program->get_compilation_context_ptr();
    return ctx ? ctx->pending_count() : 0;
}

ssep_manager::step_key ssep_manager::make_key() const {
    step_key key;
    const auto collect = [](const primitive_inst& inst) {
        binding b;
        b.owner = &inst;
        const size_t n = inst.outputs_memory_count();
        b.mems.reserve(n);
        b.layouts.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            b.mems.push_back(inst.output_memory_ptr(i));
            b.layouts.push_back(inst.get_output_layout(i));
        }
        return b;
    };
    key.inputs.reserve(_net._inputs.size());
    for (const auto& inst : _net._inputs) {
        key.inputs.push_back(collect(*inst));
    }
    key.outputs.reserve(_net._outputs.size());
    for (const auto& inst : _net._outputs) {
        key.outputs.push_back(collect(*inst));
    }
    for (const auto& [name, variable] : _net._variables_states) {
        binding b;
        b.owner = variable.get();
        b.mems.push_back(variable->get_memory());
        b.layouts.push_back(variable->get_layout());
        b.is_set = variable->is_set();
        key.variables.push_back(std::move(b));
    }
    return key;
}

bool ssep_manager::same_key(const step_key& a, const step_key& b, std::string& why) const {
    const auto& engine = _net.get_engine();
    const auto same_bindings = [&](const std::vector<binding>& x, const std::vector<binding>& y, const char* what) {
        if (x.size() != y.size()) {
            why = std::string(what) + " count";
            return false;
        }
        for (size_t i = 0; i < x.size(); ++i) {
            const auto& p = x[i];
            const auto& q = y[i];
            if (p.owner != q.owner || p.is_set != q.is_set || p.mems.size() != q.mems.size() || p.layouts != q.layouts) {
                why = std::string(what) + " " + std::to_string(i) + " layout";
                return false;
            }
            for (size_t j = 0; j < p.mems.size(); ++j) {
                const auto& m = p.mems[j];
                const auto& n = q.mems[j];
                if (m == n) {
                    continue;
                }
                if (!m || !n || !engine.is_the_same_buffer(*m, *n) || m->get_layout() != n->get_layout()) {
                    why = std::string(what) + " " + std::to_string(i) + " memory";
                    return false;
                }
            }
        }
        return true;
    };
    return same_bindings(a.inputs, b.inputs, "input") && same_bindings(a.outputs, b.outputs, "output") &&
           same_bindings(a.variables, b.variables, "variable");
}

void ssep_manager::invalidate(const char* reason) {
    ++_epoch;
    _last_invalidation = reason;
}

void ssep_manager::retire(step_capture::ptr plan) {
    if (!plan) {
        return;
    }
    if (_retired && _retired->is_busy()) {
        _zombies.push_back(std::move(_retired));
    }
    _retired = std::move(plan);
}

void ssep_manager::drop_plan() {
    retire(std::move(_plan));
    _plan = nullptr;
    _replays_since_shadow = 0;
}

void ssep_manager::capture_unusable(const std::string& reason) {
    _reasons[short_reason(reason)]++;
    ++_consecutive_unusable;
    if (_consecutive_unusable >= unusable_captures_before_backoff) {
        // Captures cost a forced argument update of every kernel: back off while the network does not settle
        _backoff = std::min<size_t>(max_backoff_steps, size_t{1} << std::min<size_t>(_consecutive_unusable - unusable_captures_before_backoff + 1, 8));
    }
}

bool ssep_manager::try_replay(const std::vector<event::ptr>& deps) {
    _step_start = clock::now();
    _stats.steps++;
    _zombies.erase(std::remove_if(_zombies.begin(),
                                  _zombies.end(),
                                  [](const step_capture::ptr& z) {
                                      return !z->is_busy();
                                  }),
                   _zombies.end());
    if (!_plan) {
        return false;
    }

    std::string why;
    const char* miss = nullptr;
    if (_plan_epoch != _epoch) {
        miss = "epoch";
        why = _last_invalidation;
        _stats.misses_epoch++;
    } else if (_net._reset_arguments) {
        miss = "epoch";
        why = "arguments must be reset";
        _stats.misses_epoch++;
    } else if (!same_key(_plan_key, make_key(), why)) {
        miss = "key";
        _stats.misses_key++;
    } else if (!_plan->probes_hold(why)) {
        miss = "probe";
        _stats.misses_probe++;
    } else if (_plan_while_compiling && pending_compilations() == 0) {
        // Async compilation finished: one normal step picks up the new impls, then the network is captured again
        miss = "compilation";
        why = "async compilation finished";
        _stats.misses_compilation++;
    }
    if (miss) {
        log(2, std::string("plan miss (") + miss + "): " + why);
        drop_plan();
        return false;
    }

    if (_mode >= 2 && _shadow_period > 0 && ++_replays_since_shadow >= static_cast<size_t>(_shadow_period)) {
        // Run this step normally and compare its capture with the plan
        _replays_since_shadow = 0;
        _shadow_step = true;
        return false;
    }

    _plan->replay(deps);
    for (auto& inst : _net._exec_order) {
        inst->clear_events();
        inst->reset_flags();
    }
    _stats.replays++;
    const double us = elapsed_us();
    _stats.replay_host_us += us;
    if (_verbose >= 2) {
        std::ostringstream ss;
        ss << std::fixed << std::setprecision(1) << "replay " << _plan->num_kernels() << " kernels in " << us << " us";
        log(2, ss.str());
    }
    return true;
}

bool ssep_manager::begin_step() {
    if (_disabled) {
        return false;
    }
    if (_backoff > 0 && !_shadow_step) {
        --_backoff;
        return false;
    }
    auto& stream = _net.get_stream();
    _recorder = stream.create_step_recorder(_net.get_config());
    if (!_recorder) {
        _disabled = true;
        log(1, "disabled: the stream does not support step capture");
        return false;
    }
    stream.set_dispatch_tap(_recorder.get());
    _capturing = true;
    _capture_epoch = _epoch;
    return true;
}

void ssep_manager::on_prepare(const primitive_inst& inst) {
    _recorder->set_owner(&inst.id());
}

void ssep_manager::on_execute(primitive_inst& inst) {
    if (inst.get_flag(ExecutionFlags::SKIP)) {
        return;
    }
    if (inst.has_inner_networks() || inst.use_unfused_subgraph()) {
        // Inner networks run host logic of their own (loop, condition, unfused subgraphs)
        _recorder->fail("inner network in " + inst.id());
        return;
    }
    auto* impl = inst.get_impl();
    if (inst.can_be_optimized() || impl == nullptr || impl->is_cpu() || impl->is_onednn()) {
        return;
    }
    // Static primitives bind their arguments once, so the capture would not see them: rebind every kernel now.
    // ocl_v2 impls bind in execute() when the flag is set.
    try {
        inst.set_flag(ExecutionFlags::ARG_UPDATE_REQUIRED);
        inst.set_arguments();
    } catch (const std::exception& e) {
        _recorder->fail("forced argument update of " + inst.id() + " failed: " + e.what());
    }
}

void ssep_manager::end_step(bool succeeded) {
    if (!_capturing) {
        _stats.normal_steps++;
        _stats.normal_host_us += elapsed_us();
        return;
    }
    _net.get_stream().set_dispatch_tap(nullptr);
    _capturing = false;
    auto cap = _recorder->finish();
    _recorder.reset();
    _stats.normal_steps++;
    _stats.captures++;
    _stats.capture_host_us += elapsed_us();
    const bool shadow = _shadow_step;
    _shadow_step = false;

    if (!succeeded || _capture_epoch != _epoch) {
        _prev = nullptr;
        return;
    }
    auto key = make_key();
    if (!cap->failure().empty()) {
        _stats.capture_failures++;
        log(1, "capture not replayable: " + cap->failure());
        _prev = nullptr;
        if (shadow) {
            drop_plan();
        }
        capture_unusable("not replayable: " + cap->failure());
        return;
    }

    std::string diff;
    if (shadow) {
        _stats.shadow_checks++;
        if (_plan && same_key(_plan_key, key, diff) && cap->same_as(*_plan, diff)) {
            log(2, "shadow check passed");
            return;
        }
        _stats.shadow_mismatches++;
        // A plan that differs from a normal step would compute wrong results: stop using SSEP on this network
        std::cerr << "[SSEP] net " << _net.get_id() << ": shadow check failed, SSEP disabled: " << diff << std::endl;
        drop_plan();
        _disabled = true;
        return;
    }

    // Two consecutive captures that match arm a plan. Right after a plan was dropped, a single capture is enough when it
    // only differs from that (validated) plan in the memory it binds, e.g. after an input buffer grew: shapes, launch
    // sizes, scalars and uploaded bytes are those of the steady state of the dropped plan.
    bool single = false;
    const bool matches_prev = _prev && _prev_epoch == _epoch && same_key(_prev_key, key, diff) && cap->same_as(*_prev, diff);
    if (!matches_prev && !_prev && _retired) {
        std::string why;
        single = cap->same_structure(*_retired, why);
        if (!single) {
            log(2, "single-capture arm rejected: " + why);
        }
    }
    if (matches_prev || single) {
        const auto arm_start = clock::now();
        cap->arm(_retired.get());
        _stats.arm_host_us += std::chrono::duration<double, std::micro>(clock::now() - arm_start).count();
        if (_retired && _retired->is_busy()) {
            _zombies.push_back(std::move(_retired));
        }
        _retired = nullptr;
        _plan = std::move(cap);
        _plan_key = std::move(key);
        _plan_epoch = _epoch;
        _plan_while_compiling = pending_compilations() > 0;
        _replays_since_shadow = 0;
        _prev = nullptr;
        _consecutive_unusable = 0;
        _backoff = 0;
        _stats.arms++;
        _stats.single_capture_arms += single ? 1 : 0;
        log(1, std::string(single ? "armed (single capture)" : "armed") + " after step " + std::to_string(_stats.steps) + ": " + _plan->summary() +
                   (_plan_while_compiling ? " (async compilation pending)" : ""));
        return;
    }
    if (_prev) {
        _stats.capture_mismatches++;
        log(1, "captures differ: " + diff);
        capture_unusable("captures differ: " + diff);
    }
    _prev = std::move(cap);
    _prev_key = std::move(key);
    _prev_epoch = _epoch;
}

}  // namespace cldnn
