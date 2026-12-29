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
add_library(lune STATIC src/metal/context.mm)
target_include_directories(lune PUBLIC src)
target_compile_definitions(lune PRIVATE LUNE_METALLIB_PATH="${METALLIB}")
target_link_libraries(lune PUBLIC "-framework Foundation" "-framework Metal")
add_dependencies(lune shaders)

# --- Tools ---
add_executable(lune-microbench tools/microbench.mm)
target_link_libraries(lune-microbench PRIVATE lune)

# --- Tests: each TEST(name) in tests/*.mm is its own CTest entry ---
enable_testing()
file(GLOB TEST_SOURCES CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/tests/*.mm ${CMAKE_SOURCE_DIR}/tests/*.cpp)
add_executable(lune-tests ${TEST_SOURCES})
target_link_libraries(lune-tests PRIVATE lune)
foreach(src ${TEST_SOURCES})
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${src})
  file(STRINGS ${src} lines REGEX "^TEST\\(")
  foreach(line ${lines})
    string(REGEX REPLACE "^TEST\\(([A-Za-z0-9_]+)\\).*" "\\1" t "${line}")
    add_test(NAME ${t} COMMAND lune-tests ${t})
  endforeach()
endforeach()
