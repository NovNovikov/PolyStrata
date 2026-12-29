// Included by forward.cu with CUDA runtime types and the CPU-testable planner.
__global__ void hy4_gather_experts_k(const uint8_t* source, uint8_t* dest,
                                    MappedExpertGather plan) {
    const auto job = plan.jobs[blockIdx.y];
    const unsigned role = blockIdx.z;
    const auto* src = source + job.source + plan.source_plane[role];
    auto* dst = dest + plan.dest_plane[role] + uint64_t(job.slot) * plan.dest_stride[role];
    const uint64_t words = plan.bytes[role] / sizeof(uint4);
    uint64_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned step = gridDim.x * blockDim.x;
    const auto* src4 = reinterpret_cast<const uint4*>(src);
    auto* dst4 = reinterpret_cast<uint4*>(dst);
    for (; i < words; i += step) dst4[i] = src4[i];
    // The logical plane size can be shorter than its padded slot.
    if (!blockIdx.x && threadIdx.x < plan.bytes[role] % sizeof(uint4)) {
        const auto tail = words * sizeof(uint4) + threadIdx.x;
        dst[tail] = src[tail];
    }
}
