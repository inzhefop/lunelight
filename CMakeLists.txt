cmake_minimum_required(VERSION 3.28)
project(lunelight LANGUAGES CXX OBJCXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_OBJCXX_STANDARD 23)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_compile_options(-Wall -Wextra -Wpedantic -Wshadow -Wno-gnu -mcpu=native
  $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)

# --- Metal shaders: every kernels/*.metal is compiled into one lunelight.metallib ---
set(METAL_FLAGS -std=metal4.1 -mmacosx-version-min=27.3 -Wall -Wextra -Werror -O3
  -I ${CMAKE_SOURCE_DIR}/kernels)
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
  list(APPEND METAL_FLAGS -gline-tables-only -frecord-sources)
endif()

file(GLOB METAL_SOURCES CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/kernels/*.metal)
file(GLOB METAL_HEADERS CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/kernels/*.h)
set(METAL_AIR)
foreach(src ${METAL_SOURCES})
  get_filename_component(name ${src} NAME_WE)
  set(air ${CMAKE_BINARY_DIR}/air/${name}.air)
  add_custom_command(OUTPUT ${air}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/air
    COMMAND xcrun -sdk macosx metal ${METAL_FLAGS} -c ${src} -o ${air}
    DEPENDS ${src} ${METAL_HEADERS} VERBATIM)
  list(APPEND METAL_AIR ${air})
endforeach()
set(METALLIB ${CMAKE_BINARY_DIR}/lunelight.metallib)
add_custom_command(OUTPUT ${METALLIB}
  COMMAND xcrun -sdk macosx metallib ${METAL_AIR} -o ${METALLIB}
  DEPENDS ${METAL_AIR} VERBATIM)
add_custom_target(shaders ALL DEPENDS ${METALLIB})

# --- Engine library ---
add_library(lune STATIC src/metal/context.mm src/text/tokenizer.cpp
  src/model/safetensors.cpp src/model/quant.cpp src/model/source.cpp src/model/layout.cpp src/model/calibrate.cpp src/model/weights.cpp src/model/reference.mm src/engine/engine.mm src/engine/generator.mm src/engine/kv_store.mm src/sample/sampler.cpp src/sample/speculate.cpp
  src/server/http.cpp src/server/request.cpp src/server/server.mm)
target_include_directories(lune PUBLIC src)
target_include_directories(lune SYSTEM PUBLIC vendor)
target_compile_definitions(lune PRIVATE LUNE_METALLIB_PATH="${METALLIB}" LUNE_WEB_DIR="${CMAKE_SOURCE_DIR}/web" ACCELERATE_NEW_LAPACK)
target_link_libraries(lune PUBLIC "-framework Foundation" "-framework Metal" "-framework Accelerate")
add_dependencies(lune shaders)

# --- Tools ---
add_executable(lunelight tools/lunelight.mm)
target_link_libraries(lunelight PRIVATE lune)
add_executable(lune-microbench tools/microbench.mm)
target_link_libraries(lune-microbench PRIVATE lune)
add_executable(lune-verify tools/verify.mm)
target_link_libraries(lune-verify PRIVATE lune)
add_executable(lune-bench tools/bench.mm)
target_link_libraries(lune-bench PRIVATE lune)
add_executable(lune-generate tools/generate.mm)
target_link_libraries(lune-generate PRIVATE lune)
add_executable(lune-selfplay tools/selfplay.mm)
target_link_libraries(lune-selfplay PRIVATE lune)
add_executable(lune-layout tools/layout.mm)
target_link_libraries(lune-layout PRIVATE lune)
add_executable(lune-export tools/export.mm)
target_link_libraries(lune-export PRIVATE lune)
add_executable(lune-teacher tools/teacher.mm)
target_link_libraries(lune-teacher PRIVATE lune)

add_executable(lune-states tools/states.mm)
target_link_libraries(lune-states PRIVATE lune)
add_executable(lune-calibrate tools/calibrate.mm)
target_link_libraries(lune-calibrate PRIVATE lune)
target_compile_definitions(lune-calibrate PRIVATE ACCELERATE_NEW_LAPACK)
add_executable(lune-check tools/check.mm)
target_link_libraries(lune-check PRIVATE lune)
add_executable(lune-convert tools/convert.cpp)
target_link_libraries(lune-convert PRIVATE lune)
add_executable(lune-tokenize tools/tokenize.cpp)
target_link_libraries(lune-tokenize PRIVATE lune)

# --- Tests: each TEST(name) in tests/*.mm is its own CTest entry ---
enable_testing()
file(GLOB TEST_SOURCES CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/tests/*.mm ${CMAKE_SOURCE_DIR}/tests/*.cpp)
add_executable(lune-tests ${TEST_SOURCES})
target_link_libraries(lune-tests PRIVATE lune)
target_compile_definitions(lune-tests PRIVATE LUNE_MODELS_DIR="${CMAKE_SOURCE_DIR}/models")
foreach(src ${TEST_SOURCES})
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${src})
  file(STRINGS ${src} lines REGEX "^TEST\\(")
  foreach(line ${lines})
    string(REGEX REPLACE "^TEST\\(([A-Za-z0-9_]+)\\).*" "\\1" t "${line}")
    add_test(NAME ${t} COMMAND lune-tests ${t})
  endforeach()
endforeach()
