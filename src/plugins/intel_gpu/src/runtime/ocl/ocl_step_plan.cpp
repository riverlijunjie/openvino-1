// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "ocl_step_plan.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <sstream>

#include "intel_gpu/runtime/utils.hpp"
#include "ocl_event.hpp"
#include "ocl_kernel.hpp"
#include "ocl_memory.hpp"
#include "ocl_stream.hpp"

#ifdef ENABLE_ONEDNN_FOR_GPU
#    include <oneapi/dnnl/dnnl_ocl.hpp>
#endif

namespace cldnn {
namespace ocl {

namespace {

// Bigger host reads or host-to-device copies make the step not replayable: probes are compared on every replay and
// host bytes are kept by the plan
constexpr size_t max_probe_bytes = 256 * 1024;
constexpr size_t max_host_write_bytes = 1024 * 1024;

const std::string unknown_owner = "<no primitive>";

/// The allocation a buffer argument, copy or fill refers to. Holds the allocation alive while a plan references it.
struct mem_binding {
    enum class kind : uint8_t { none, usm, buffer, image, host };
    kind k = kind::none;
    allocation_type type = allocation_type::unknown;
    const void* addr = nullptr;  // usm/host: address; buffer/image: cl_mem handle
    size_t size = 0;
    memory::cptr mem;              // kernel arguments: the bound memory object
    std::shared_ptr<void> keep;  // otherwise: a reference to the backend allocation

    bool same(const mem_binding& o) const {
        return k == o.k && addr == o.addr;
    }
    bool overlaps(const void* p, size_t bytes) const {
        if (k != kind::usm && k != kind::host) {
            return false;
        }
        const auto* a = static_cast<const uint8_t*>(addr);
        const auto* b = static_cast<const uint8_t*>(p);
        return a < b + bytes && b < a + size;
    }
};

mem_binding make_binding(const memory& m, bool keep_alive) {
    mem_binding b;
    b.type = m.get_allocation_type();
    b.size = m.size();
    if (m.get_layout().format.is_image_2d()) {
        b.k = mem_binding::kind::image;
        const auto& img = downcast<const gpu_image2d>(m);
        b.addr = img.get_buffer().get();
        if (keep_alive) {
            b.keep = std::make_shared<cl::Image2D>(img.get_buffer());
        }
    } else if (memory_capabilities::is_usm_type(b.type)) {
        b.k = mem_binding::kind::usm;
        const auto& usm = downcast<const gpu_usm>(m);
        b.addr = usm.buffer_ptr();
        if (keep_alive) {
            b.keep = std::make_shared<cl::UsmMemory>(usm.get_buffer());
        }
    } else if (b.type == allocation_type::cl_mem) {
        b.k = mem_binding::kind::buffer;
        const auto& buf = downcast<const gpu_buffer>(m);
        b.addr = buf.get_buffer().get();
        if (keep_alive) {
            b.keep = std::make_shared<cl::Buffer>(buf.get_buffer());
        }
    } else {
        // Plain host memory attached to a memory object: nothing to keep alive here
        b.k = mem_binding::kind::host;
        b.addr = m.buffer_ptr();
    }
    return b;
}

struct kernel_arg {
    enum class kind : uint8_t { mem, scalar, local };
    uint32_t idx = 0;
    kind k = kind::mem;
    argument_desc::Types type = argument_desc::Types::INPUT;
    mem_binding mem;
    uint32_t size = 0;   // scalar size in bytes, or local memory size
    uint64_t value = 0;  // scalar bits

    bool same(const kernel_arg& o) const {
        if (idx != o.idx || k != o.k) {
            return false;
        }
        if (k == kind::mem) {
            return mem.same(o.mem);
        }
        return size == o.size && value == o.value;
    }
    bool writes_device_memory() const {
        return k == kind::mem && (type == argument_desc::Types::OUTPUT || type == argument_desc::Types::INTERNAL_BUFFER);
    }
};

uint32_t scalar_size(scalar_desc::Types t) {
    switch (t) {
    case scalar_desc::Types::UINT8:
    case scalar_desc::Types::INT8:
        return 1;
    case scalar_desc::Types::UINT16:
    case scalar_desc::Types::INT16:
        return 2;
    case scalar_desc::Types::UINT32:
    case scalar_desc::Types::INT32:
    case scalar_desc::Types::FLOAT32:
        return 4;
    case scalar_desc::Types::UINT64:
    case scalar_desc::Types::INT64:
    case scalar_desc::Types::FLOAT64:
        return 8;
    }
    return 0;
}

// Mirrors set_arguments_impl() in ocl_stream.cpp: called after it succeeded for the same arguments
std::vector<kernel_arg> resolve_args(const arguments_desc& args, const kernel_arguments_data& data, std::string& error) {
    using args_t = argument_desc::Types;
    std::vector<kernel_arg> resolved;
    resolved.reserve(args.size());
    for (uint32_t i = 0; i < static_cast<uint32_t>(args.size()); i++) {
        kernel_arg a;
        a.idx = i;
        a.type = args[i].t;
        switch (args[i].t) {
        case args_t::INPUT:
        case args_t::INPUT_OF_FUSED_PRIMITIVE:
        case args_t::INTERNAL_BUFFER:
        case args_t::OUTPUT:
        case args_t::WEIGHTS:
        case args_t::BIAS:
        case args_t::WEIGHTS_ZERO_POINTS:
        case args_t::ACTIVATIONS_ZERO_POINTS:
        case args_t::COMPENSATION:
        case args_t::SCALE_TABLE:
        case args_t::SLOPE:
        case args_t::CELL:
        case args_t::SHAPE_INFO: {
            const auto* mem = get_arg_memory(args[i], data);
            if (mem == nullptr || *mem == nullptr) {
                error = "argument " + std::to_string(i) + " has no memory";
                return {};
            }
            a.k = kernel_arg::kind::mem;
            a.mem = make_binding(**mem, false);
            a.mem.mem = *mem;
            break;
        }
        case args_t::SCALAR: {
            if (!data.scalars || args[i].index >= data.scalars->size()) {
                error = "scalar argument " + std::to_string(i) + " is missing";
                return {};
            }
            const auto& scalar = (*data.scalars)[args[i].index];
            a.k = kernel_arg::kind::scalar;
            a.size = scalar_size(scalar.t);
            std::memcpy(&a.value, &scalar.v, a.size);
            break;
        }
        case args_t::LOCAL_MEMORY_SIZE:
            if (!data.local_memory_args || args[i].index >= data.local_memory_args->size()) {
                error = "local memory argument " + std::to_string(i) + " is missing";
                return {};
            }
            a.k = kernel_arg::kind::local;
            a.size = static_cast<uint32_t>(data.local_memory_args->at(args[i].index));
            break;
        default:
            error = "argument " + std::to_string(i) + " has an unsupported type";
            return {};
        }
        resolved.push_back(std::move(a));
    }
    return resolved;
}

void bind_arg(ocl_kernel_type& kernel, const kernel_arg& a, const cl::UsmHelper& usm_helper) {
    cl_int status = CL_SUCCESS;
    switch (a.k) {
    case kernel_arg::kind::mem:
        switch (a.mem.k) {
        case mem_binding::kind::usm:
            status = usm_helper.set_kernel_arg_mem_pointer(kernel, a.idx, a.mem.addr);
            break;
        case mem_binding::kind::buffer:
        case mem_binding::kind::image: {
            auto handle = static_cast<cl_mem>(const_cast<void*>(a.mem.addr));
            status = clSetKernelArg(kernel.get(), a.idx, sizeof(cl_mem), &handle);
            break;
        }
        default:
            status = CL_INVALID_ARG_VALUE;
            break;
        }
        break;
    case kernel_arg::kind::scalar:
        status = clSetKernelArg(kernel.get(), a.idx, a.size, &a.value);
        break;
    case kernel_arg::kind::local:
        status = clSetKernelArg(kernel.get(), a.idx, a.size, nullptr);
        break;
    }
    OPENVINO_ASSERT(status == CL_SUCCESS, "[GPU] SSEP: failed to bind argument ", a.idx, " of a private kernel, error ", status);
}

uint64_t hash_bytes(const void* data, size_t size) {
    // FNV-1a, 8 bytes at a time
    uint64_t h = 1469598103934665603ULL;
    const auto* p = static_cast<const uint8_t*>(data);
    size_t i = 0;
    for (; i + 8 <= size; i += 8) {
        uint64_t v;
        std::memcpy(&v, p + i, 8);
        h = (h ^ v) * 1099511628211ULL;
    }
    for (; i < size; ++i) {
        h = (h ^ p[i]) * 1099511628211ULL;
    }
    return h;
}

struct command {
    enum class type : uint8_t { kernel, copy, host_write, fill, barrier, onednn };
    type t = type::kernel;
    const std::string* owner = nullptr;

    // kernel
    std::shared_ptr<ocl_kernel_type> orig;  // the enqueued kernel object, retained
    std::string kernel_id;
    cl_uint dims = 0;
    cl_uint local_dims = 0;
    size_t gws[3] = {0, 0, 0};
    size_t lws[3] = {0, 0, 0};
    std::vector<kernel_arg> args;
    std::shared_ptr<ocl_kernel_type> priv;  // private clone the plan enqueues
    std::vector<kernel_arg> priv_bound;     // arguments currently bound to `priv`

    // copy, host_write, fill
    mem_binding dst;
    mem_binding src;
    size_t dst_offset = 0;
    size_t src_offset = 0;
    size_t size = 0;
    unsigned char pattern = 0;
    std::vector<uint8_t> bytes;

#ifdef ENABLE_ONEDNN_FOR_GPU
    dnnl::primitive prim;
    std::unordered_map<int, dnnl::memory> dnnl_args;
    std::vector<memory::cptr> pinned;
#endif
};

const char* type_name(command::type t) {
    switch (t) {
    case command::type::kernel:
        return "kernel";
    case command::type::copy:
        return "copy";
    case command::type::host_write:
        return "host_write";
    case command::type::fill:
        return "fill";
    case command::type::barrier:
        return "barrier";
    case command::type::onednn:
        return "onednn";
    }
    return "?";
}

const std::string& name_of(const std::string* owner) {
    return owner ? *owner : unknown_owner;
}

bool same_owner(const std::string* a, const std::string* b) {
    return a == b || (a && b && *a == *b);
}

// Host bytes written through a mapping (e.g. shape_info, outputs of CPU impls)
struct host_write_lock {
    const std::string* owner = nullptr;
    const void* addr = nullptr;
    size_t size = 0;
    uint64_t hash = 0;
};

// Host bytes the host read through a mapping: the captured step was computed from them
struct probe {
    const std::string* owner = nullptr;
    mem_binding mem;
    const uint8_t* ptr = nullptr;
    std::vector<uint8_t> bytes;
};

}  // namespace

class ocl_step_capture : public step_capture {
public:
    ocl_step_capture(ocl_stream& stream, size_t flush_interval, int64_t pace_ns)
        : _stream(stream),
          _flush_interval(flush_interval),
          _pace(std::chrono::nanoseconds(pace_ns)) {}

    ~ocl_step_capture() override = default;

    const std::string& failure() const override {
        return _failure;
    }

    bool same_as(const step_capture& other_base, std::string& difference) const override {
        return compare(other_base, difference, false);
    }

    bool same_structure(const step_capture& other_base, std::string& difference) const override {
        return compare(other_base, difference, true);
    }

    bool compare(const step_capture& other_base, std::string& difference, bool any_memory) const {
        const auto* other = dynamic_cast<const ocl_step_capture*>(&other_base);
        if (!other) {
            difference = "different capture types";
            return false;
        }
        if (_commands.size() != other->_commands.size()) {
            difference = "command count " + std::to_string(other->_commands.size()) + " -> " + std::to_string(_commands.size());
            // Report the first diverging command as well
        }
        const size_t n = std::min(_commands.size(), other->_commands.size());
        for (size_t i = 0; i < n; ++i) {
            const auto& a = other->_commands[i];
            const auto& b = _commands[i];
            std::string why;
            if (!same_command(a, b, why, any_memory)) {
                std::ostringstream ss;
                if (!difference.empty()) {
                    ss << difference << "; ";
                }
                ss << "command " << i << " (" << type_name(b.t) << " of " << name_of(b.owner) << "): " << why;
                difference = ss.str();
                return false;
            }
        }
        if (_commands.size() != other->_commands.size()) {
            return false;
        }
        if (any_memory) {
            // `other` is a validated plan: host-mapped writes it did on every step would have to be repeated with values
            // that may follow the new bindings
            if (!other->_host_writes.empty()) {
                difference = "the previous plan writes host-visible memory through mappings";
                return false;
            }
            // A host read the validated plan does not do is host logic that runs once after the change (e.g. dispatch
            // data refreshed for new shapes, which reads tensor values). The next step does not repeat it, so a plan
            // armed from this capture would miss on its probe right away: let a second capture decide.
            for (const auto& pr : _probes) {
                const bool known = std::any_of(other->_probes.begin(), other->_probes.end(), [&](const probe& q) {
                    return same_owner(q.owner, pr.owner) && q.mem.k == pr.mem.k && q.bytes.size() == pr.bytes.size();
                });
                if (!known) {
                    difference = "host read of " + std::to_string(pr.bytes.size()) + " bytes by " + name_of(pr.owner) + " is not done by the previous plan";
                    return false;
                }
            }
            return true;
        }
        // Bytes written through host mappings are not replayed: the buffers keep them. This capture may skip writes of
        // `other` (the first step after a shape change refreshes shape_info, the next one finds it unchanged), but every
        // write it does must be one of `other`, with the same bytes.
        size_t j = 0;
        for (size_t i = 0; i < _host_writes.size(); ++i) {
            const auto& b = _host_writes[i];
            const auto same = [&](const auto& a) {
                return same_owner(a.owner, b.owner) && a.addr == b.addr && a.size == b.size && a.hash == b.hash;
            };
            while (j < other->_host_writes.size() && !same(other->_host_writes[j])) {
                ++j;
            }
            if (j == other->_host_writes.size()) {
                difference = "host write " + std::to_string(i) + " by " + name_of(b.owner) + " (" + std::to_string(b.size) +
                             " bytes) is not done by the previous capture (" + std::to_string(other->_host_writes.size()) + " -> " +
                             std::to_string(_host_writes.size()) + " writes)";
                return false;
            }
            ++j;
        }
        return true;
    }

    void arm(step_capture* previous_base) override {
        auto* previous = dynamic_cast<ocl_step_capture*>(previous_base);
        // Private kernels of the previous plan, by the kernel they were cloned from
        std::unordered_map<cl_kernel, std::vector<command*>> reusable;
        if (previous && previous != this) {
            for (auto& c : previous->_commands) {
                if (c.t == command::type::kernel && c.priv) {
                    reusable[c.orig->get()].push_back(&c);
                }
            }
            for (auto& r : reusable) {
                std::reverse(r.second.begin(), r.second.end());
            }
        }

        const auto& usm_helper = _stream.get_usm_helper();
        for (auto& c : _commands) {
            if (c.t != command::type::kernel) {
                continue;
            }
            auto it = reusable.find(c.orig->get());
            if (it != reusable.end() && !it->second.empty()) {
                command* prev = it->second.back();
                it->second.pop_back();
                c.priv = std::move(prev->priv);
                c.priv_bound = std::move(prev->priv_bound);
                ++_reused_kernels;
            } else {
                c.priv = std::make_shared<ocl_kernel_type>(c.orig->clone());
                c.priv_bound.clear();
                ++_created_kernels;
            }
            const bool same_layout = c.priv_bound.size() == c.args.size();
            for (size_t i = 0; i < c.args.size(); ++i) {
                if (same_layout && c.priv_bound[i].same(c.args[i])) {
                    continue;
                }
                bind_arg(*c.priv, c.args[i], usm_helper);
                ++_bound_args;
            }
            c.priv_bound = c.args;
        }
        _armed = true;
    }

    bool is_armed() const override {
        return _armed;
    }

    bool probes_hold(std::string& why) const override {
        for (const auto& p : _probes) {
            if (std::memcmp(p.ptr, p.bytes.data(), p.bytes.size()) != 0) {
                why = "host-read bytes of " + name_of(p.owner) + " changed";
                return false;
            }
        }
        return true;
    }

    void replay(const std::vector<event::ptr>& deps) override {
        OPENVINO_ASSERT(_armed, "[GPU] SSEP: replay of a plan that is not armed");
        auto& queue = _stream.get_cl_queue();
        cl_command_queue q = queue.get();
        const auto& usm_helper = _stream.get_usm_helper();
        if (!deps.empty()) {
            _stream.enqueue_barrier(deps);
        }

        size_t since_flush = 0;
        // A replay enqueues much faster than the normal path. On B70 back-to-back enqueues (~2 us apart) made the GPU
        // run the same kernels ~10% slower than when they arrive >= ~4 us apart, so kernel enqueues are paced.
        using pace_clock = std::chrono::steady_clock;
        const bool paced = _pace.count() > 0;
        pace_clock::time_point last_enqueue{};
        for (auto& c : _commands) {
            switch (c.t) {
            case command::type::kernel: {
                if (paced) {
                    if (last_enqueue != pace_clock::time_point{}) {
                        const auto next = last_enqueue + _pace;
                        while (pace_clock::now() < next) {
                        }
                    }
                    last_enqueue = pace_clock::now();
                }
                cl_int err = clEnqueueNDRangeKernel(q, c.priv->get(), c.dims, nullptr, c.gws, c.local_dims ? c.lws : nullptr, 0, nullptr, nullptr);
                if (err != CL_SUCCESS) {
                    OPENVINO_THROW("[GPU] SSEP replay: clEnqueueNDRangeKernel failed for ", c.kernel_id, " of ", name_of(c.owner), " with error ", err);
                }
                break;
            }
            case command::type::copy:
                replay_copy(c, queue, usm_helper);
                break;
            case command::type::host_write:
                if (c.dst.k == mem_binding::kind::usm) {
                    usm_helper.enqueue_memcpy(queue, static_cast<uint8_t*>(const_cast<void*>(c.dst.addr)) + c.dst_offset, c.bytes.data(), c.size, false);
                } else {
                    auto& buf = *std::static_pointer_cast<cl::Buffer>(c.dst.keep);
                    queue.enqueueWriteBuffer(buf, CL_FALSE, c.dst_offset, c.size, c.bytes.data());
                }
                break;
            case command::type::fill:
                if (c.dst.k == mem_binding::kind::usm) {
                    cl_int err = usm_helper.enqueue_fill_mem(queue, const_cast<void*>(c.dst.addr), &c.pattern, sizeof(c.pattern), c.size);
                    OPENVINO_ASSERT(err == CL_SUCCESS, "[GPU] SSEP replay: clEnqueueMemFillINTEL failed with error ", err);
                } else {
                    auto& buf = *std::static_pointer_cast<cl::Buffer>(c.dst.keep);
                    queue.enqueueFillBuffer<unsigned char>(buf, c.pattern, 0, c.size);
                }
                break;
            case command::type::barrier:
                clEnqueueBarrierWithWaitList(q, 0, nullptr, nullptr);
                break;
            case command::type::onednn:
#ifdef ENABLE_ONEDNN_FOR_GPU
                c.prim.execute(_stream.get_onednn_stream(), c.dnnl_args);
#endif
                break;
            }
            if (_flush_interval != 0 && ++since_flush == _flush_interval) {
                clFlush(q);
                since_flush = 0;
            }
        }
        if (_has_host_bytes) {
            // Host bytes of host-to-device copies must outlive the copies
            cl::Event tail;
            queue.enqueueMarkerWithWaitList(nullptr, &tail);
            _tail = tail;
        }
        clFlush(q);
    }

    bool is_busy() const override {
        if (!_has_host_bytes || _tail.get() == nullptr) {
            return false;
        }
        cl_int status = CL_COMPLETE;
        clGetEventInfo(_tail.get(), CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof(status), &status, nullptr);
        return status != CL_COMPLETE && status >= 0;
    }

    std::string summary() const override {
        size_t counts[6] = {};
        for (const auto& c : _commands) {
            counts[static_cast<size_t>(c.t)]++;
        }
        std::ostringstream ss;
        ss << "kernels=" << counts[0] << " copies=" << counts[1] << " host_writes=" << counts[2] << " fills=" << counts[3]
           << " barriers=" << counts[4] << " onednn=" << counts[5] << " probes=" << _probes.size() << " host_locked_writes=" << _host_writes.size()
           << " syncs=" << _syncs;
        if (_armed) {
            ss << " private_kernels(new=" << _created_kernels << " reused=" << _reused_kernels << " bound_args=" << _bound_args << ")";
        }
        return ss.str();
    }

    size_t num_kernels() const override {
        return static_cast<size_t>(std::count_if(_commands.begin(), _commands.end(), [](const command& c) {
            return c.t == command::type::kernel;
        }));
    }

private:
    static bool same_binding_args(const std::vector<kernel_arg>& a, const std::vector<kernel_arg>& b, std::string& why, bool any_memory) {
        if (a.size() != b.size()) {
            why = "argument count";
            return false;
        }
        for (size_t i = 0; i < a.size(); ++i) {
            const bool same = any_memory && a[i].k == kernel_arg::kind::mem
                                  ? a[i].idx == b[i].idx && b[i].k == kernel_arg::kind::mem && a[i].mem.k == b[i].mem.k
                                  : a[i].same(b[i]);
            if (!same) {
                std::ostringstream ss;
                ss << "argument " << i;
                if (a[i].k == kernel_arg::kind::mem) {
                    ss << " buffer " << a[i].mem.addr << " -> " << b[i].mem.addr;
                } else {
                    ss << " value " << a[i].value << " -> " << b[i].value;
                }
                why = ss.str();
                return false;
            }
        }
        return true;
    }

    static bool same_command(const command& a, const command& b, std::string& why, bool any_memory) {
        const auto same_mem = [any_memory](const mem_binding& x, const mem_binding& y) {
            return any_memory ? x.k == y.k : x.same(y);
        };
        if (a.t != b.t) {
            why = std::string("type ") + type_name(a.t) + " -> " + type_name(b.t);
            return false;
        }
        if (!same_owner(a.owner, b.owner)) {
            why = "owner " + name_of(a.owner) + " -> " + name_of(b.owner);
            return false;
        }
        switch (a.t) {
        case command::type::kernel:
            if (a.orig->get() != b.orig->get()) {
                why = "kernel " + a.kernel_id + " -> " + b.kernel_id;
                return false;
            }
            if (a.dims != b.dims || a.local_dims != b.local_dims || !std::equal(a.gws, a.gws + 3, b.gws) || !std::equal(a.lws, a.lws + 3, b.lws)) {
                std::ostringstream ss;
                ss << "work sizes of " << a.kernel_id << " gws=[" << a.gws[0] << "," << a.gws[1] << "," << a.gws[2] << "] -> [" << b.gws[0] << ","
                   << b.gws[1] << "," << b.gws[2] << "]";
                why = ss.str();
                return false;
            }
            if (!same_binding_args(a.args, b.args, why, any_memory)) {
                why = a.kernel_id + ": " + why;
                return false;
            }
            return true;
        case command::type::copy:
            if (!same_mem(a.dst, b.dst) || !same_mem(a.src, b.src) || a.dst_offset != b.dst_offset || a.src_offset != b.src_offset || a.size != b.size) {
                why = "copy buffers or size";
                return false;
            }
            return true;
        case command::type::host_write:
            if (!same_mem(a.dst, b.dst) || a.dst_offset != b.dst_offset || a.size != b.size || a.bytes != b.bytes) {
                why = "host-to-device copy destination or bytes";
                return false;
            }
            return true;
        case command::type::fill:
            if (!same_mem(a.dst, b.dst) || a.pattern != b.pattern || a.size != b.size) {
                why = "fill buffer or pattern";
                return false;
            }
            return true;
        case command::type::barrier:
            return true;
        case command::type::onednn:
#ifdef ENABLE_ONEDNN_FOR_GPU
            if (a.prim.get() != b.prim.get()) {
                why = "oneDNN primitive";
                return false;
            }
            if (a.dnnl_args.size() != b.dnnl_args.size()) {
                why = "oneDNN argument count";
                return false;
            }
            for (const auto& [key, mem] : a.dnnl_args) {
                auto it = b.dnnl_args.find(key);
                if (it == b.dnnl_args.end() || (!any_memory && it->second.get_data_handle() != mem.get_data_handle())) {
                    why = "oneDNN argument " + std::to_string(key);
                    return false;
                }
            }
#endif
            return true;
        }
        return true;
    }

    void replay_copy(const command& c, const cl::CommandQueue& queue, const cl::UsmHelper& usm_helper) const {
        const bool dst_usm = c.dst.k == mem_binding::kind::usm;
        const bool src_usm = c.src.k == mem_binding::kind::usm;
        if (dst_usm && src_usm) {
            usm_helper.enqueue_memcpy(queue,
                                      static_cast<uint8_t*>(const_cast<void*>(c.dst.addr)) + c.dst_offset,
                                      static_cast<const uint8_t*>(c.src.addr) + c.src_offset,
                                      c.size,
                                      false);
        } else if (!dst_usm && !src_usm) {
            auto& dst = *std::static_pointer_cast<cl::Buffer>(c.dst.keep);
            auto& src = *std::static_pointer_cast<cl::Buffer>(c.src.keep);
            queue.enqueueCopyBuffer(src, dst, c.src_offset, c.dst_offset, c.size);
        } else if (dst_usm) {
            auto& src = *std::static_pointer_cast<cl::Buffer>(c.src.keep);
            queue.enqueueReadBuffer(src, CL_FALSE, c.src_offset, c.size, static_cast<uint8_t*>(const_cast<void*>(c.dst.addr)) + c.dst_offset);
        } else {
            auto& dst = *std::static_pointer_cast<cl::Buffer>(c.dst.keep);
            queue.enqueueWriteBuffer(dst, CL_FALSE, c.dst_offset, c.size, static_cast<const uint8_t*>(c.src.addr) + c.src_offset);
        }
    }

public:
    // Filled by ocl_step_recorder while the step is captured
    ocl_stream& _stream;
    size_t _flush_interval;
    // Minimum interval between two kernel enqueues of a replay
    std::chrono::nanoseconds _pace;
    std::vector<command> _commands;
    std::vector<host_write_lock> _host_writes;
    std::vector<probe> _probes;
    std::string _failure;
    size_t _syncs = 0;
    bool _has_host_bytes = false;
    bool _armed = false;
    size_t _created_kernels = 0;
    size_t _reused_kernels = 0;
    size_t _bound_args = 0;
    cl::Event _tail;
};

struct ocl_step_recorder::state {
    state(ocl_stream& s, size_t flush_interval, int64_t pace_ns) : stream(s), cap(std::make_shared<ocl_step_capture>(s, flush_interval, pace_ns)) {}

    ocl_stream& stream;
    std::shared_ptr<ocl_step_capture> cap;
    const std::string* owner = nullptr;
    // Arguments last bound to each kernel handle
    std::unordered_map<cl_kernel, std::vector<kernel_arg>> bound_args;
    struct pending_write {
        const std::string* owner;
        const void* ptr;
        size_t size;
    };
    std::unordered_map<const memory*, pending_write> write_locks;
    bool synced = false;
    std::string sync_reason;
    size_t onednn_requests = 0;
    size_t onednn_executes = 0;

    void fail(const std::string& reason) {
        if (cap->_failure.empty()) {
            cap->_failure = reason;
        }
    }
    std::string where() const {
        return " (" + name_of(owner) + ")";
    }
};

ocl_step_recorder::ocl_step_recorder(ocl_stream& stream, const ExecutionConfig& config)
    : _state(std::make_unique<state>(stream,
                                     static_cast<size_t>(std::max(0, config.get_ssep_flush_interval())),
                                     static_cast<int64_t>(std::max(0, config.get_ssep_replay_pace_ns())))) {}

ocl_step_recorder::~ocl_step_recorder() = default;

void ocl_step_recorder::set_owner(const std::string* owner) {
    _state->owner = owner;
}

void ocl_step_recorder::fail(const std::string& reason) {
    _state->fail(reason);
}

void ocl_step_recorder::on_set_args(const kernel& k, const kernel_arguments_desc& desc, const kernel_arguments_data& data) {
    const auto& handle = downcast<const ocl_kernel>(k).get_handle();
    std::string error;
    auto args = resolve_args(desc.arguments, data, error);
    if (!error.empty()) {
        _state->fail("unresolvable arguments of " + k.get_id() + ": " + error + _state->where());
        return;
    }
    _state->bound_args[handle.get()] = std::move(args);
}

void ocl_step_recorder::on_kernel(const kernel& k, const kernel_arguments_desc& desc) {
    const auto& handle = downcast<const ocl_kernel>(k).get_handle();
    auto it = _state->bound_args.find(handle.get());
    if (it == _state->bound_args.end()) {
        _state->fail("kernel " + k.get_id() + " enqueued without observed arguments" + _state->where());
        return;
    }
    command c;
    c.t = command::type::kernel;
    c.owner = _state->owner;
    c.orig = std::make_shared<ocl_kernel_type>(handle);
    c.kernel_id = k.get_id();
    const auto& global = desc.workGroups.global;
    const auto& local = desc.workGroups.local;
    if (global.empty() || global.size() > 3 || local.size() > 3) {
        _state->fail("kernel " + k.get_id() + " has unsupported work sizes" + _state->where());
        return;
    }
    c.dims = static_cast<cl_uint>(global.size());
    c.local_dims = static_cast<cl_uint>(local.size());
    std::copy(global.begin(), global.end(), c.gws);
    std::copy(local.begin(), local.end(), c.lws);
    c.args = it->second;
    _state->cap->_commands.push_back(std::move(c));
}

void ocl_step_recorder::on_copy(const memory& dst, size_t dst_offset, const memory& src, size_t src_offset, size_t size) {
    command c;
    c.t = command::type::copy;
    c.owner = _state->owner;
    c.dst = make_binding(dst, true);
    c.src = make_binding(src, true);
    const auto supported = [](const mem_binding& b) {
        return b.k == mem_binding::kind::usm || b.k == mem_binding::kind::buffer;
    };
    if (!supported(c.dst) || !supported(c.src)) {
        _state->fail("copy between unsupported memory types" + _state->where());
        return;
    }
    c.dst_offset = dst_offset;
    c.src_offset = src_offset;
    c.size = size;
    _state->cap->_commands.push_back(std::move(c));
}

void ocl_step_recorder::on_host_write(const memory& dst, size_t dst_offset, const void* src, size_t size) {
    command c;
    c.t = command::type::host_write;
    c.owner = _state->owner;
    c.dst = make_binding(dst, true);
    if (c.dst.k != mem_binding::kind::usm && c.dst.k != mem_binding::kind::buffer) {
        _state->fail("host-to-device copy into unsupported memory" + _state->where());
        return;
    }
    if (size > max_host_write_bytes) {
        _state->fail("host-to-device copy of " + std::to_string(size) + " bytes" + _state->where());
        return;
    }
    c.dst_offset = dst_offset;
    c.size = size;
    c.bytes.assign(static_cast<const uint8_t*>(src), static_cast<const uint8_t*>(src) + size);
    _state->cap->_has_host_bytes = true;
    _state->cap->_commands.push_back(std::move(c));
}

void ocl_step_recorder::on_host_read(const memory& /* src */, size_t size, bool /* blocking */) {
    _state->fail("device-to-host copy of " + std::to_string(size) + " bytes" + _state->where());
}

void ocl_step_recorder::on_fill(const memory& dst, unsigned char pattern, size_t size) {
    command c;
    c.t = command::type::fill;
    c.owner = _state->owner;
    c.dst = make_binding(dst, true);
    if (c.dst.k != mem_binding::kind::usm && c.dst.k != mem_binding::kind::buffer) {
        _state->fail("fill of unsupported memory" + _state->where());
        return;
    }
    c.pattern = pattern;
    c.size = size;
    _state->cap->_commands.push_back(std::move(c));
}

void ocl_step_recorder::on_lock(const memory& mem, mem_lock_type type, const void* host_ptr, bool synced) {
    if (synced) {
        _state->fail("host mapped device memory (" + std::to_string(mem.size()) + " bytes)" + _state->where());
        return;
    }
    if (host_ptr == nullptr || mem.size() == 0) {
        return;
    }
    if (type != mem_lock_type::write) {
        if (_state->synced) {
            _state->fail("host read after " + _state->sync_reason + _state->where());
            return;
        }
        if (mem.size() > max_probe_bytes) {
            _state->fail("host read of " + std::to_string(mem.size()) + " bytes" + _state->where());
            return;
        }
        probe p;
        p.owner = _state->owner;
        p.mem = make_binding(mem, true);
        if (p.mem.k == mem_binding::kind::host) {
            _state->fail("host read of attached host memory" + _state->where());
            return;
        }
        p.ptr = static_cast<const uint8_t*>(host_ptr);
        p.bytes.assign(p.ptr, p.ptr + mem.size());
        _state->cap->_probes.push_back(std::move(p));
    }
    if (type != mem_lock_type::read) {
        _state->write_locks[&mem] = {_state->owner, host_ptr, mem.size()};
    }
}

void ocl_step_recorder::on_unlock(const memory& mem, const void* host_ptr) {
    auto it = _state->write_locks.find(&mem);
    if (it == _state->write_locks.end()) {
        return;
    }
    host_write_lock w;
    w.owner = it->second.owner;
    w.addr = host_ptr;
    w.size = it->second.size;
    w.hash = hash_bytes(host_ptr, w.size);
    _state->cap->_host_writes.push_back(w);
    _state->write_locks.erase(it);
}

void ocl_step_recorder::on_barrier() {
    command c;
    c.t = command::type::barrier;
    c.owner = _state->owner;
    _state->cap->_commands.push_back(std::move(c));
}

void ocl_step_recorder::on_marker() {
    // An in-order queue orders the commands without markers, and a replay produces no events
}

void ocl_step_recorder::on_host_sync(const char* reason) {
    _state->cap->_syncs++;
    if (!_state->synced) {
        _state->synced = true;
        _state->sync_reason = std::string(reason) + _state->where();
    }
}

#ifdef ENABLE_ONEDNN_FOR_GPU
void ocl_step_recorder::on_onednn_stream_request() {
    _state->onednn_requests++;
}

void ocl_step_recorder::on_onednn(const dnnl::primitive& prim, const std::unordered_map<int, dnnl::memory>& args, std::vector<memory::cptr> pinned) {
    _state->onednn_executes++;
    command c;
    c.t = command::type::onednn;
    c.owner = _state->owner;
    c.prim = prim;
    c.dnnl_args = args;
    c.pinned = std::move(pinned);
    _state->cap->_commands.push_back(std::move(c));
}
#endif

step_capture::ptr ocl_step_recorder::finish() {
    auto& st = *_state;
    auto& cap = *st.cap;
    if (st.onednn_requests != st.onednn_executes) {
        st.fail("the oneDNN stream was used " + std::to_string(st.onednn_requests) + " times for " + std::to_string(st.onednn_executes) +
                " captured oneDNN primitives");
    }
    if (!st.write_locks.empty()) {
        st.fail("host memory still mapped at the end of the step (" + name_of(st.write_locks.begin()->second.owner) + ")");
    }
    // Bytes the host writes through a mapping are not replayed: the buffer keeps the bytes of the captured step. That is
    // only valid if the device never writes into it.
    if (cap._failure.empty() && !cap._host_writes.empty()) {
        for (const auto& c : cap._commands) {
            const auto conflicts = [&](const mem_binding& b) {
                return std::any_of(cap._host_writes.begin(), cap._host_writes.end(), [&](const host_write_lock& w) {
                    return b.overlaps(w.addr, w.size);
                });
            };
            bool conflict = false;
            if (c.t == command::type::kernel) {
                conflict = std::any_of(c.args.begin(), c.args.end(), [&](const kernel_arg& a) {
                    return a.writes_device_memory() && conflicts(a.mem);
                });
            } else if (c.t == command::type::copy || c.t == command::type::host_write || c.t == command::type::fill) {
                conflict = conflicts(c.dst);
            }
            if (conflict) {
                st.fail("memory written by the host is also written by the device (" + name_of(c.owner) + ")");
                break;
            }
        }
    }
    // One probe per range is enough: the first read sees the state the step started from
    std::vector<probe> unique;
    for (auto& p : cap._probes) {
        const bool seen = std::any_of(unique.begin(), unique.end(), [&](const probe& u) {
            return u.ptr == p.ptr && u.bytes.size() == p.bytes.size();
        });
        if (!seen) {
            unique.push_back(std::move(p));
        }
    }
    cap._probes = std::move(unique);
    st.bound_args.clear();
    return st.cap;
}

}  // namespace ocl
}  // namespace cldnn
