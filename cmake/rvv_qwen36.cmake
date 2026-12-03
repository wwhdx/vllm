# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

enable_language(C)
find_package(OpenMP REQUIRED COMPONENTS C)

set(rvv_dir "${CMAKE_SOURCE_DIR}/benchmarks/kernels/cpu")
add_library(rvv_qwen36 SHARED
    "${rvv_dir}/rvv_linear.c"
    "${rvv_dir}/rvv_rms_norm.c"
    "${rvv_dir}/rvv_gdn_conv.c"
    "${rvv_dir}/rvv_gdn_recurrent.c"
    "${rvv_dir}/rvv_gdn_layer.c"
    "${rvv_dir}/rvv_moe.c"
    "${rvv_dir}/rvv_moe_packed.c"
    "${rvv_dir}/rvv_moe_codec.c"
    "${rvv_dir}/rvv_rope.c"
    "${rvv_dir}/rvv_decoder_layer.c"
)
set_target_properties(rvv_qwen36 PROPERTIES PREFIX "")
target_compile_definitions(rvv_qwen36 PRIVATE RVV_TARGET_EVB2)
target_compile_options(rvv_qwen36 PRIVATE -march=rv64gcv_zvbb_zvfbfwma -mabi=lp64d)
target_link_options(rvv_qwen36 PRIVATE "LINKER:-z,defs")
target_link_libraries(rvv_qwen36 PRIVATE OpenMP::OpenMP_C m)

add_library(rvv_moe_router SHARED "${rvv_dir}/rvv_moe_router.cpp")
set_target_properties(rvv_moe_router PROPERTIES
    PREFIX ""
    INSTALL_RPATH "$ORIGIN/../torch/lib"
)
if (TORCH_CXX_FLAGS)
    separate_arguments(rvv_torch_cxx_flags NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
    target_compile_options(rvv_moe_router PRIVATE ${rvv_torch_cxx_flags})
endif()
target_link_options(rvv_moe_router PRIVATE "LINKER:-z,defs")
target_link_libraries(rvv_moe_router PRIVATE torch_cpu c10)

add_dependencies(_C rvv_qwen36 rvv_moe_router)
install(TARGETS rvv_qwen36 rvv_moe_router LIBRARY DESTINATION vllm COMPONENT _C)
install(FILES
    "${rvv_dir}/rvv_decoder_backend.py"
    "${rvv_dir}/rvv_gdn_conv_backend.py"
    "${rvv_dir}/rvv_gdn_recurrent_backend.py"
    "${rvv_dir}/rvv_linear_backend.py"
    "${rvv_dir}/rvv_mmap_experts.py"
    "${rvv_dir}/rvv_moe_backend.py"
    "${rvv_dir}/rvv_moe_codec.py"
    "${rvv_dir}/rvv_rope_backend.py"
    "${rvv_dir}/rvv_sampling_backend.py"
    "${rvv_dir}/rvv_worker.py"
    DESTINATION vllm/v1/worker/cpu/rvv
    COMPONENT _C
)
