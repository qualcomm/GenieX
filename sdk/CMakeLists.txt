cmake_minimum_required(VERSION 3.16)
# C compiler is required by native dependencies.
project(geniex C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED true)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED true)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(ANDROID)
    # CMake disables RPATH on Android, but API 24+ supports $ORIGIN in DT_RUNPATH.
    set(CMAKE_SHARED_LIBRARY_RUNTIME_C_FLAG "-Wl,-rpath,")
    set(CMAKE_SHARED_LIBRARY_RUNTIME_CXX_FLAG "-Wl,-rpath,")
endif()

# Set RPATH configuration for all targets to use relative paths
set(CMAKE_BUILD_RPATH "$ORIGIN")
set(CMAKE_INSTALL_RPATH "$ORIGIN")
set(CMAKE_BUILD_WITH_INSTALL_RPATH ON)

# Set UTF-8 encoding for MSVC
add_compile_options("$<$<AND:$<C_COMPILER_ID:MSVC>,$<NOT:$<COMPILE_LANGUAGE:CUDA>>>:/utf-8>")
add_compile_options("$<$<AND:$<CXX_COMPILER_ID:MSVC>,$<NOT:$<COMPILE_LANGUAGE:CUDA>>>:/utf-8>")

if(WIN32)
    add_compile_definitions(WIN32_LEAN_AND_MEAN NOMINMAX)
endif()

set(GENIEX_VERSION "v0.0.0" CACHE STRING "GenieX library version")

# ===============================================================================
# Build Options
# ===============================================================================

option(GENIEX_PLUGIN_LLAMA_CPP  "Enable llama.cpp backend"       ON)
option(GENIEX_PLUGIN_QAIRT      "Enable QAIRT backend"           ON)
option(GENIEX_BENCHMARK         "Build benchmark example"        OFF)
option(GENIEX_CPU_ONLY          "CPU inference only, baseline ISA" OFF)

message(STATUS "=============== Options ===============")
message(STATUS "GENIEX_VERSION:          ${GENIEX_VERSION}")
message(STATUS "GENIEX_PLUGIN_LLAMA_CPP: ${GENIEX_PLUGIN_LLAMA_CPP}")
message(STATUS "GENIEX_PLUGIN_QAIRT:     ${GENIEX_PLUGIN_QAIRT}")
message(STATUS "GENIEX_BENCHMARK:        ${GENIEX_BENCHMARK}")
message(STATUS "GENIEX_CPU_ONLY:         ${GENIEX_CPU_ONLY}")
message(STATUS "=======================================")

# ===============================================================================
# Rust Model Manager
# ===============================================================================
set(RUST_MM_DIR "${CMAKE_CURRENT_SOURCE_DIR}/model-manager")
# Place cargo's target dir inside the CMake build directory so a clean
# build (`rm -rf build/` / `cmake --build --target clean`) wipes the
# Rust artifacts too. Otherwise stale staticlibs in
# model-manager/target/ silently survive clean builds.
set(RUST_TARGET_ROOT "${CMAKE_CURRENT_BINARY_DIR}/cargo-target")
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(RUST_PROFILE "debug")
    set(RUST_BUILD_FLAG "")
else()
    set(RUST_PROFILE "release")
    set(RUST_BUILD_FLAG "--release")
endif()

# Cross-compile cases we cover here:
#   - Android: x86_64 Linux container targeting aarch64-linux-android.
#   - Linux aarch64 from a non-aarch64 host (CI Docker container).
# Windows native ARM64 runs host == target, so plain `cargo build` is
# correct there.
if(CMAKE_SYSTEM_NAME STREQUAL "Android")
    # NDK host tag is hard-coded (linux-x86_64 CI image); API level
    # matches sdk/CMakePresets.json (ANDROID_PLATFORM=android-31).
    set(_ndk_bin
        "$ENV{ANDROID_NDK_ROOT}/toolchains/llvm/prebuilt/linux-x86_64/bin")
    # cc-rs (pulled in by transitive C deps like onig_sys) looks for an
    # un-suffixed `aarch64-linux-android-clang`; the NDK only ships the
    # API-versioned wrapper. Point CC/AR at the real names so Rust
    # build scripts can invoke clang without relying on the short form.
    set(RUST_CARGO_ENV
        CARGO_TARGET_DIR=${RUST_TARGET_ROOT}
        CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER=${_ndk_bin}/aarch64-linux-android31-clang
        CC_aarch64_linux_android=${_ndk_bin}/aarch64-linux-android31-clang
        AR_aarch64_linux_android=${_ndk_bin}/llvm-ar)
    set(RUST_CARGO_TARGET_FLAGS --target aarch64-linux-android)
    set(RUST_TARGET_DIR "${RUST_TARGET_ROOT}/aarch64-linux-android/${RUST_PROFILE}")
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux"
       AND CMAKE_SYSTEM_PROCESSOR STREQUAL "aarch64"
       AND NOT CMAKE_HOST_SYSTEM_PROCESSOR STREQUAL "aarch64")
    # Pin the linker to the aarch64 cross-gcc; rustc otherwise links via
    # rust-lld pointed at the host (x86_64) gcc-ld, which breaks once a
    # dependency is emitted as a shared object.
    # gcc-13 matches the on-device libstdc++ ABI (#458); the *-unknown-* names
    # are symlinks from the toolchain image.
    set(RUST_CARGO_ENV
        CARGO_TARGET_DIR=${RUST_TARGET_ROOT}
        CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc-13
        CC_aarch64_unknown_linux_gnu=aarch64-linux-gnu-gcc-13
        AR_aarch64_unknown_linux_gnu=aarch64-linux-gnu-ar)
    set(RUST_CARGO_TARGET_FLAGS --target aarch64-unknown-linux-gnu)
    set(RUST_TARGET_DIR "${RUST_TARGET_ROOT}/aarch64-unknown-linux-gnu/${RUST_PROFILE}")
else()
    set(RUST_CARGO_ENV CARGO_TARGET_DIR=${RUST_TARGET_ROOT})
    set(RUST_CARGO_TARGET_FLAGS "")
    set(RUST_TARGET_DIR "${RUST_TARGET_ROOT}/${RUST_PROFILE}")
endif()

# cargo's static-library output file name is platform-dependent:
# Windows produces `<crate>.lib`, everything else produces
# `lib<crate>.a`. We export RUST_MODEL_LIB as the absolute path the
# linker will consume.
if(WIN32)
    set(RUST_MODEL_LIB "${RUST_TARGET_DIR}/geniex_model.lib")
else()
    set(RUST_MODEL_LIB "${RUST_TARGET_DIR}/libgeniex_model.a")
endif()

# Always invoke cargo and let it decide whether to rebuild — CMake has
# no visibility into the Rust source graph, so an OUTPUT-driven custom
# command would skip cargo whenever libgeniex_model.a happens to exist,
# even after the Rust sources change. cargo's own incremental check is
# cheap and authoritative; if nothing changed it won't touch the .a.
add_custom_target(model_manager_build ALL
    BYPRODUCTS "${RUST_MODEL_LIB}"
    COMMAND ${CMAKE_COMMAND} -E env ${RUST_CARGO_ENV}
            cargo build ${RUST_BUILD_FLAG} ${RUST_CARGO_TARGET_FLAGS}
            --manifest-path "${RUST_MM_DIR}/Cargo.toml"
    WORKING_DIRECTORY "${RUST_MM_DIR}"
    COMMENT "Building model manager (${RUST_PROFILE})"
    VERBATIM
)

enable_testing()

# ===============================================================================
# Third-party patches
# ===============================================================================
# Apply local patches to vendored submodules at configure time so the submodules
# themselves stay pointed at upstream commits. Runs every configure and detects
# an already-patched tree via `git apply --reverse --check`, so `git submodule
# update --force` or a manual submodule revert can't silently leave a
# half-patched build. Rebasing a submodule onto a new upstream tip requires
# refreshing the corresponding .patch.
#
# * llama-hexagon-release-sessions.patch exposes a
#   "ggml_backend_hexagon_release_sessions" entry via get_proc_address, used by
#   the llama.cpp plugin to tear down HTP FastRPC channels on model unload so
#   QAIRT's HTP re-init is not poisoned by stale sessions. See
#   sdk/plugins/llama_cpp/src/llm.cpp for the caller.
# * llama-hexagon-power-mode-setter.patch is a permanent GenieX addition on top
#   of upstream's HTP power-mode table: exposes "ggml_backend_hexagon_set_power_mode"
#   via get_proc_address so the llama.cpp plugin can change the power mode
#   per-model (upstream only reads it once, from GGML_HEXAGON_POWER_MODE, at
#   backend-registry construction). See
#   sdk/plugins/llama_cpp/src/htp_session.cpp for the caller.
# * llama-hexagon-drop-batch-on-mmap-failure.patch drops the pending op batch when
#   fastrpc_mmap of its buffers fails. Otherwise ~llama_context's synchronize
#   retries the mapping and throws out of a destructor, so the plugin's NPU
#   ubatch fallback (warmup_with_ubatch_fallback) aborts instead of retrying.
#   It also signals the cross-session fences in the dropped batch, or a peer
#   HTP session of a layer split waits on them forever.
# * llama-hexagon-remap-on-mmap-failure.patch unmaps a session's buffers and maps
#   them again largest first when one fails to map. Buffers map lazily per op
#   batch, so a large one first used late (the output weight) can find the IOVA
#   space fragmented although everything fits in that order (Qwen3.5-4B on both
#   IQ9 NPUs at n_ubatch 1024).
# * llama-hexagon-no-pipeline-parallel.patch reports no event support, so
#   llama.cpp keeps pipeline parallelism off. Its four input copies per split
#   make an IQ9 layer split map most of each peer's compute buffer into the
#   first session over the first few requests, past what the NPU ubatch
#   fallback's warmup mapped (Gemma4-E4B at n_ubatch 1024 failed mid-request).
# * llama-hexagon-mmap-error-detail.patch puts the session, buffer size, FastRPC
#   error and errno in the fastrpc_mmap exception text. Callers see only the
#   exception ("creating llm error: ..."), not the backend's own error log.
# * llama-hexagon-foreign-extra.patch keeps the Hexagon tensor flags, which live in
#   tensor->extra, off tensors in another backend's buffer. In a hybrid split the
#   graph passes follow view_src into OpenCL tensors and cut their extra pointer
#   to 32 bits, so ggml-opencl crashed on it (LFM2-VL-450M). See GenieX #1734.
# * llama-opencl-adreno-cpy-constreg.patch works around an Adreno OpenCL
#   compiler crash: kernel_cpy_f32_f32_pack's min(ne00, get_local_size(0))
#   emits an IMINrr with two constant-class operands, which the driver's
#   instruction validator rejects (NumConstRegsError). See GenieX #1250. The
#   same fix is applied to kernel_add: the strength-reduced
#   get_local_size(0) * nb0X step emits an equivalent UMULLrr, hit on a
#   QCS9075 board (Adreno driver 1.855.3) during VLM inference. See
#   qcom-ai-hub/geniex#1566. The Q4_K noshuffle GEMV workaround
#   (ADRENO_6XX_Q4K_CONSTREG_WORKAROUND) is enabled on every Adreno 6xx
#   (originally only 643); Adreno 663 on IQ-9075 hits the same UMULLrr on
#   BLOCK_STRIDE_A at kernel load, aborting every GPU run.
# * llama-opencl-adreno-xmem-gemm-off.patch defaults the Adreno xmem F16xF32
#   GEMM path (upstream #27640) back to off. On this Adreno generation it
#   corrupts output after repeated model loads through the same OpenCL
#   context (quality/logits-parity tests pass individually, fail once several
#   gpu/hybrid models have loaded in one process); upstream's own
#   GGML_OPENCL_ADRENO_XMEM_GEMM=0 override confirms the fix.
# * llama-opencl-adreno-f16-mrow-wgsize.patch falls back from the f16 mrow decode
#   GEMV to the 1row kernel when CL_KERNEL_WORK_GROUP_SIZE is below the 64x16
#   work-group it launches. Adreno 663 caps it at 896, so clEnqueueNDRangeKernel
#   returned -54 and aborted gemma-4 on IQ-9075.
# * llama-opencl-adreno-q6k-tiled-wgsize.patch keeps Q6_K lm_head/token_embd off
#   the tiled layout when the tiled GEMV/GEMM kernels' CL_KERNEL_WORK_GROUP_SIZE
#   is below the 64x4 work-group they launch. Adreno 830 (compiler E031.47.18.47)
#   caps the tiled GEMM at 192, so a multi-row Q6_K lm_head returned -54 from
#   clEnqueueNDRangeKernel; SM8750 phones abort the same way in GPU warmup.
# * whisper-hexagon-kv-view-2d.patch writes and reads the KV caches through 2D
#   views with the source shape (ggml-org/whisper.cpp#4266). ggml-hexagon cannot
#   convert and reshape in one CPY, so without it whisper aborts at init on HTP.
function(geniex_apply_patches _dir)
    foreach(_patch ${ARGN})
        if(EXISTS "${_patch}")
            execute_process(
                COMMAND ${GIT_EXECUTABLE} -C "${_dir}" apply --reverse --check "${_patch}"
                RESULT_VARIABLE _reverse_check_rc
                OUTPUT_QUIET ERROR_QUIET)
            if(NOT _reverse_check_rc EQUAL 0)
                message(STATUS "Applying patch: ${_patch}")
                execute_process(
                    COMMAND ${GIT_EXECUTABLE} -C "${_dir}" apply "${_patch}"
                    RESULT_VARIABLE _apply_rc)
                if(NOT _apply_rc EQUAL 0)
                    message(FATAL_ERROR
                        "Failed to apply ${_patch} to ${_dir}. "
                        "If the submodule was bumped, refresh the patch against the new tip.")
                endif()
            endif()
        endif()
    endforeach()
endfunction()

if(GENIEX_PLUGIN_LLAMA_CPP)
    set(_LLAMA_PATCHES)
    if(GGML_HEXAGON)
        list(APPEND _LLAMA_PATCHES
            "${CMAKE_CURRENT_SOURCE_DIR}/patches/llama-hexagon-release-sessions.patch"
            "${CMAKE_CURRENT_SOURCE_DIR}/patches/llama-hexagon-power-mode-setter.patch"
            "${CMAKE_CURRENT_SOURCE_DIR}/patches/llama-hexagon-drop-batch-on-mmap-failure.patch"
            "${CMAKE_CURRENT_SOURCE_DIR}/patches/llama-hexagon-remap-on-mmap-failure.patch"
            "${CMAKE_CURRENT_SOURCE_DIR}/patches/llama-hexagon-no-pipeline-parallel.patch"
            "${CMAKE_CURRENT_SOURCE_DIR}/patches/llama-hexagon-mmap-error-detail.patch"
            "${CMAKE_CURRENT_SOURCE_DIR}/patches/llama-hexagon-foreign-extra.patch")
    endif()
    if(GGML_OPENCL)
        list(APPEND _LLAMA_PATCHES
            "${CMAKE_CURRENT_SOURCE_DIR}/patches/llama-opencl-adreno-cpy-constreg.patch"
            "${CMAKE_CURRENT_SOURCE_DIR}/patches/llama-opencl-adreno-xmem-gemm-off.patch"
            "${CMAKE_CURRENT_SOURCE_DIR}/patches/llama-opencl-adreno-f16-mrow-wgsize.patch"
            "${CMAKE_CURRENT_SOURCE_DIR}/patches/llama-opencl-adreno-q6k-tiled-wgsize.patch")
    endif()
    find_package(Git QUIET REQUIRED)
    geniex_apply_patches("${CMAKE_CURRENT_SOURCE_DIR}/../third-party/llama.cpp" ${_LLAMA_PATCHES})
    geniex_apply_patches("${CMAKE_CURRENT_SOURCE_DIR}/../third-party/whisper.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/patches/whisper-hexagon-kv-view-2d.patch")
endif()

# headers

set(COMMON_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/include)

# compile definitions

add_compile_definitions(PROJECT_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
if(GENIEX_CPU_ONLY)
    add_compile_definitions(GENIEX_CPU_ONLY)
endif()

# subdirectories

add_subdirectory(./src)
add_subdirectory(./plugins)
if(GENIEX_BENCHMARK)
    add_subdirectory(./benchmark)
endif()
