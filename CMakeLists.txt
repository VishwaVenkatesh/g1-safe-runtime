cmake_minimum_required(VERSION 3.22)
project(g1_safe_runtime CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_BUILD_RPATH_USE_ORIGIN OFF)

# Uses the MuJoCo that comes with `pip install mujoco`.
find_package(Python3 REQUIRED COMPONENTS Interpreter)
execute_process(COMMAND ${Python3_EXECUTABLE} -c "import mujoco,os;print(os.path.dirname(mujoco.__file__))"
  OUTPUT_VARIABLE MUJOCO_DIR OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
file(GLOB MUJOCO_LIB ${MUJOCO_DIR}/libmujoco.so.*)
if(NOT MUJOCO_LIB)
  message(FATAL_ERROR "libmujoco not found in ${MUJOCO_DIR}")
endif()

set(RUST_LIB ${CMAKE_SOURCE_DIR}/rust/target/release/libg1_guard.a)
add_custom_command(OUTPUT ${RUST_LIB}
  COMMAND cargo build --release
  WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/rust
  DEPENDS ${CMAKE_SOURCE_DIR}/rust/src/lib.rs ${CMAKE_SOURCE_DIR}/rust/Cargo.toml)
add_custom_target(rust_guard DEPENDS ${RUST_LIB})

add_library(g1rt STATIC src/guard.cpp src/observer.cpp src/policy.cpp src/estimator.cpp)
target_include_directories(g1rt PUBLIC include ${MUJOCO_DIR}/include)
target_compile_options(g1rt PRIVATE -Wall -Wextra -ffp-contract=off)
set_source_files_properties(src/policy.cpp PROPERTIES COMPILE_OPTIONS "-O3;-ffast-math;-march=native")
target_link_libraries(g1rt PUBLIC ${MUJOCO_LIB} ${RUST_LIB} pthread dl)
add_dependencies(g1rt rust_guard)

add_executable(g1_experiments src/main.cpp)
target_link_libraries(g1_experiments g1rt)
add_executable(g1_tests tests/tests.cpp)
target_link_libraries(g1_tests g1rt)
