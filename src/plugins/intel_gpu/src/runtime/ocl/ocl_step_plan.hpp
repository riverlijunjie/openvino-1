// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "intel_gpu/runtime/dispatch_tap.hpp"
#include "intel_gpu/runtime/execution_config.hpp"
#include "ocl_common.hpp"

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace cldnn {
namespace ocl {

class ocl_stream;
class ocl_step_capture;

/// SSEP capture on the OpenCL runtime (design doc sections 6.1-6.3, 6.8).
///
/// While installed on an ocl_stream it records every command the stream enqueues: kernels with the snapshot of the
/// arguments last bound to their cl_kernel, device copies, fills, host-to-device copies (with their bytes), barriers
/// and oneDNN primitive executions. It also tracks every host access to device-visible memory:
///  - a host sync followed by a host read, a device-to-host copy, or mapping device memory makes the step depend on
///    device data on the host, so it cannot be replayed;
///  - bytes the host reads from host-visible memory are kept as probes: a replay is only valid while they still hold;
///  - bytes the host writes through a mapping are hashed, so two captures can be compared.
class ocl_step_recorder : public step_recorder {
public:
    ocl_step_recorder(ocl_stream& stream, const ExecutionConfig& config);
    ~ocl_step_recorder() override;

    void set_owner(const std::string* owner) override;
    void on_set_args(const kernel& k, const kernel_arguments_desc& desc, const kernel_arguments_data& data) override;
    void on_kernel(const kernel& k, const kernel_arguments_desc& desc) override;
    void on_copy(const memory& dst, size_t dst_offset, const memory& src, size_t src_offset, size_t size) override;
    void on_host_write(const memory& dst, size_t dst_offset, const void* src, size_t size) override;
    void on_host_read(const memory& src, size_t size, bool blocking) override;
    void on_fill(const memory& dst, unsigned char pattern, size_t size) override;
    void on_lock(const memory& mem, mem_lock_type type, const void* host_ptr, bool synced) override;
    void on_unlock(const memory& mem, const void* host_ptr) override;
    void on_barrier() override;
    void on_marker() override;
    void on_host_sync(const char* reason) override;
#ifdef ENABLE_ONEDNN_FOR_GPU
    void on_onednn_stream_request() override;
    void on_onednn(const dnnl::primitive& prim, const std::unordered_map<int, dnnl::memory>& args, std::vector<memory::cptr> pinned) override;
#endif

    step_capture::ptr finish() override;
    void fail(const std::string& reason) override;

private:
    struct state;
    std::unique_ptr<state> _state;
};

}  // namespace ocl
}  // namespace cldnn
