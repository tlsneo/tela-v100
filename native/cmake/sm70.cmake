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
