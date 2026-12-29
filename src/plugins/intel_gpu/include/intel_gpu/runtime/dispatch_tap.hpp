// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "event.hpp"
#include "kernel.hpp"
#include "kernel_args.hpp"
#include "memory.hpp"

#include <cstddef>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef ENABLE_ONEDNN_FOR_GPU
#include <oneapi/dnnl/dnnl.hpp>
#endif

namespace cldnn {

/// Passive observer of everything a stream enqueues, and of every point where the host synchronizes with the device or
/// touches device-visible memory, while it is installed on the stream (SSEP capture, design doc section 6.1).
/// The hooks are called next to the real operation and never change execution, so a captured step is exactly as
/// correct as a normal one.
class dispatch_tap {
public:
    virtual ~dispatch_tap() = default;

    /// The primitive the following commands belong to (diagnostics only, the string outlives the capture)
    virtual void set_owner(const std::string* owner) = 0;

    /// Kernel arguments are bound to `k`. OpenCL captures them at enqueue time, so the latest binding of a kernel
    /// object is what its next enqueue uses.
    virtual void on_set_args(const kernel& k, const kernel_arguments_desc& desc, const kernel_arguments_data& data) = 0;
    virtual void on_kernel(const kernel& k, const kernel_arguments_desc& desc) = 0;

    /// Device-to-device copy
    virtual void on_copy(const memory& dst, size_t dst_offset, const memory& src, size_t src_offset, size_t size) = 0;
    /// Host-to-device copy; `src` is readable for the duration of the call
    virtual void on_host_write(const memory& dst, size_t dst_offset, const void* src, size_t size) = 0;
    /// Device-to-host copy: the host consumes device data
    virtual void on_host_read(const memory& src, size_t size, bool blocking) = 0;
    virtual void on_fill(const memory& dst, unsigned char pattern, size_t size) = 0;

    /// The host maps `mem` at `host_ptr`. `synced` is true when mapping waited for the device (device memory).
    virtual void on_lock(const memory& mem, mem_lock_type type, const void* host_ptr, bool synced) = 0;
    /// The last mapping of `mem` is about to be released: bytes the host wrote through `host_ptr` are final
    virtual void on_unlock(const memory& mem, const void* host_ptr) = 0;

    virtual void on_barrier() = 0;
    virtual void on_marker() = 0;
    /// The host waits for the device (finish, wait, event wait, blocking map...)
    virtual void on_host_sync(const char* reason) = 0;

#ifdef ENABLE_ONEDNN_FOR_GPU
    /// Somebody asked the stream for its oneDNN stream: every such request in a captured step must be followed by an
    /// on_onednn() call, otherwise oneDNN work would be missing from the capture (design doc R8 step 1)
    virtual void on_onednn_stream_request() = 0;
    virtual void on_onednn(const dnnl::primitive& prim,
                           const std::unordered_map<int, dnnl::memory>& args,
                           std::vector<memory::cptr> pinned) = 0;
#endif
};

/// The device commands of one captured execution step, made replayable by arm() (an SSEP plan)
class step_capture {
public:
    using ptr = std::shared_ptr<step_capture>;
    virtual ~step_capture() = default;

    /// Why this step cannot be replayed; empty when it can
    virtual const std::string& failure() const = 0;
    /// Same commands, launch sizes, arguments, copies, fills and host-written bytes as `other`.
    /// `difference` describes the first mismatch.
    virtual bool same_as(const step_capture& other, std::string& difference) const = 0;
    /// Like same_as(), except that the memory bound to arguments, copies and fills may differ. Bytes of host-to-device
    /// copies and scalars must be the same, `other` must not write host-visible memory through mappings, and every host
    /// read of this capture must be one `other` does as well.
    /// Used to re-arm a plan after a rebinding (e.g. a grown input buffer) from a single capture.
    virtual bool same_structure(const step_capture& other, std::string& difference) const = 0;
    /// Creates one private kernel per kernel command and binds its argument snapshot. Takes over private kernels of
    /// `previous` (a plan that will not be replayed anymore) where possible.
    virtual void arm(step_capture* previous) = 0;
    virtual bool is_armed() const = 0;
    /// Host-visible memory the host read during the captured step still holds the same bytes
    virtual bool probes_hold(std::string& why) const = 0;
    /// Enqueues the captured commands. `deps` are waited for first.
    virtual void replay(const std::vector<event::ptr>& deps) = 0;
    /// Whether resources of the last replay (host bytes of host-to-device copies) may still be in use by the device
    virtual bool is_busy() const = 0;
    virtual std::string summary() const = 0;
    virtual size_t num_kernels() const = 0;
};

/// A dispatch_tap that collects a step_capture
class step_recorder : public dispatch_tap {
public:
    virtual step_capture::ptr finish() = 0;
    /// Marks the capture as not replayable (graph level reasons, e.g. inner networks)
    virtual void fail(const std::string& reason) = 0;
};

}  // namespace cldnn
