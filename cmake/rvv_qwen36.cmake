# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

enable_language(C)
find_package(OpenMP REQUIRED COMPONENTS C)

set(rvv_dir "${CMAKE_SOURCE_DIR}/csrc/cpu/rvv")
add_library(rvv_qwen36 SHARED
    "${rvv_dir}/rvv_linear.c"
    "${rvv_dir}/rvv_lm_head_greedy.c"
    "${rvv_dir}/rvv_rms_norm.c"
    "${rvv_dir}/rvv_gdn_conv.c"
    "${rvv_dir}/rvv_gdn_recurrent.c"
    "${rvv_dir}/rvv_gdn_layer.c"
    "${rvv_dir}/rvv_moe.c"
    "${rvv_dir}/rvv_moe_q4.c"
    "${rvv_dir}/rvv_moe_q8.c"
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

set(VLLM_QWEN36_SKL "$ENV{VLLM_QWEN36_SKL}" CACHE PATH "SiFive Kernel Library source root")
if (VLLM_QWEN36_SKL)
    target_sources(rvv_qwen36 PRIVATE
        "${VLLM_QWEN36_SKL}/src/sigmoid/sigmoid_f32_zve32f.c")
    target_include_directories(rvv_qwen36 PRIVATE "${VLLM_QWEN36_SKL}/include")
    target_compile_definitions(rvv_qwen36 PRIVATE RVV_USE_SKL_SWIGLU)
    install(FILES "${VLLM_QWEN36_SKL}/LICENSE.txt" DESTINATION vllm
            RENAME LICENSE.sifive-kernel-library.txt COMPONENT _C)
endif()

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

set(VLLM_QWEN36_PACC_SDK "$ENV{VLLM_QWEN36_PACC_SDK}" CACHE PATH "PACC Mini Demo SDK root")
if (VLLM_QWEN36_PACC_SDK)
    if (NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        message(FATAL_ERROR "The PACC Mini Demo SDK requires Clang")
    endif()
    set(pacc_archive "${VLLM_QWEN36_PACC_SDK}/lib/libpacc_runtime.a")
    if (NOT EXISTS "${pacc_archive}" OR
        NOT EXISTS "${VLLM_QWEN36_PACC_SDK}/include/pacc.h")
        message(FATAL_ERROR "The PACC SDK must provide lib/libpacc_runtime.a and include/pacc.h")
    endif()
    find_package(Threads REQUIRED)
    add_library(rvv_qwen36_pacc SHARED
        "${rvv_dir}/rvv_pacc.cpp"
        "${rvv_dir}/rvv_pacc_attention.cpp"
        "${rvv_dir}/rvv_pacc_gdn.cpp")
    set_source_files_properties("${rvv_dir}/rvv_pacc_attention.cpp"
        PROPERTIES COMPILE_OPTIONS "-ffp-contract=off;-march=rv64gcv_zvbb_zfbfmin_zvfbfwma_zvfh_xsfvfexpa_xsfvfexp32e")
    set_target_properties(rvv_qwen36_pacc PROPERTIES PREFIX "")
    target_include_directories(rvv_qwen36_pacc PRIVATE "${VLLM_QWEN36_PACC_SDK}/include")
    target_compile_options(rvv_qwen36_pacc PRIVATE
        -fopenmp -march=rv64gcv_zvbb_zfbfmin_zvfbfwma -mabi=lp64d)
    target_link_options(rvv_qwen36_pacc PRIVATE
        "LINKER:-z,defs" "LINKER:-z,nodelete" "LINKER:-z,now"
        "LINKER:--exclude-libs,ALL")
    target_link_libraries(rvv_qwen36_pacc PRIVATE
        "${pacc_archive}" OpenMP::OpenMP_C Threads::Threads m)
    add_dependencies(_C rvv_qwen36_pacc)
    install(TARGETS rvv_qwen36_pacc LIBRARY DESTINATION vllm COMPONENT _C)
endif()
