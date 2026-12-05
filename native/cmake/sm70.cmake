add_library(h3_kernels STATIC src/kernels/linear/blas.cpp src/kernels/linear/a16.cu src/kernels/attn/volta.cu
  src/kernels/norm/f32.cu src/kernels/attn/volta_prepare.cu)
target_link_libraries(h3_kernels PUBLIC h3_core CUDA::cublasLt)

add_library(h3_nn STATIC src/nn/linear_a16.cpp src/nn/mlp_a16.cpp src/nn/tensor.cpp
  src/nn/norm_f32.cpp src/nn/attention_f32.cpp)
target_link_libraries(h3_nn PUBLIC h3_kernels)

if(H3_TESTS)
  enable_testing()
  set(h3_sm70_tests
    tests/cpu/core_arena.cpp
    tests/cpu/core_format.cu
    tests/cpu/core_oom_report.cpp
    tests/cpu/core_os.cpp
    tests/cpu/core_safetensors.cpp
    tests/cpu/gpu_profile.cpp
    tests/cpu/layout_regroup.cpp
    tests/l0/core_heap.cu
    tests/l0/core_io.cu
    tests/l0/gpu_read.cpp
    tests/l0/kernels_dense_gemm.cu
    tests/l0/kernels_attn_volta.cu
    tests/l0/kernels_volta_prepare.cu
    tests/l0/nn_attention_f32.cu
    tests/l0/nn_linear_a16.cu
    tests/l0/nn_a16_epilogue.cu
    tests/l0/nn_a16_chunk.cu
    tests/l0/nn_a16_lowbit.cu
    tests/l0/nn_a16_svd.cu
    tests/l1/nn_a16_checkpoint.cu
    tests/l1/nn_a16_qwen_checkpoint.cu
    tests/l1/nn_volta_ref2va.cu
  )
  foreach(file IN LISTS h3_sm70_tests)
    get_filename_component(name ${file} NAME_WE)
    get_filename_component(dir ${file} DIRECTORY)
    get_filename_component(label ${dir} NAME)
    string(REGEX MATCH "^[a-z]+" target ${name})
    h3_test(${file} ${name} ${label})
    target_link_libraries(test_${name} PRIVATE h3_${target})
  endforeach()
endif()
