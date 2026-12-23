# renderer: a Metal scene renderer whose data is matrix.
#
#   git clone --recursive https://github.com/AlanAditya/renderer.git && cd renderer
#   cmake -S . -B build && cmake --build build
#   ./build/example
#
# From another project: add_subdirectory(renderer), then link `renderer`.
cmake_minimum_required(VERSION 3.20)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

project(renderer LANGUAGES CXX OBJCXX)

option(RENDERER_EXAMPLE "Build the example (main.cpp)" ${PROJECT_IS_TOP_LEVEL})

if(NOT TARGET matrix)   # a project that already has matrix keeps its own
    if(NOT EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/matrix/CMakeLists.txt)
        message(FATAL_ERROR "matrix/ is empty: clone with --recursive, or run `git submodule update --init`")
    endif()
    add_subdirectory(matrix)
    target_compile_options(matrix PRIVATE -fobjc-arc)   # Metal objects cross into the renderer, which is ARC
endif()

# --- The shaders, in their own render.metallib (matrix's kernels are in its default.metallib).
find_program(XCRUN_EXECUTABLE xcrun REQUIRED)
set(RENDER_AIR "")
foreach(name Shaders DAGShaders)
    set(air ${CMAKE_CURRENT_BINARY_DIR}/render_air/${name}.air)
    add_custom_command(
        OUTPUT ${air}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/render_air
        COMMAND ${XCRUN_EXECUTABLE} -sdk macosx metal -c ${CMAKE_CURRENT_SOURCE_DIR}/${name}.metal -o ${air}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/${name}.metal
        COMMENT "metal: compiling ${name}.metal"
        VERBATIM)
    list(APPEND RENDER_AIR ${air})
endforeach()
set(RENDER_METALLIB ${CMAKE_CURRENT_BINARY_DIR}/render.metallib)
add_custom_command(
    OUTPUT ${RENDER_METALLIB}
    COMMAND ${XCRUN_EXECUTABLE} -sdk macosx metallib ${RENDER_AIR} -o ${RENDER_METALLIB}
    DEPENDS ${RENDER_AIR}
    COMMENT "metallib: linking render.metallib"
    VERBATIM)
add_custom_target(render_metallib DEPENDS ${RENDER_METALLIB})

# --- The library. #include "renderer/renderer.h"
add_library(renderer STATIC renderer/renderer.mm)
add_dependencies(renderer render_metallib)
target_include_directories(renderer PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(renderer PRIVATE -fobjc-arc)
target_compile_definitions(renderer PRIVATE RENDER_METALLIB_PATH="${RENDER_METALLIB}")
target_link_libraries(renderer PUBLIC matrix
    "-framework Cocoa" "-framework MetalKit" "-framework QuartzCore" "-framework ModelIO" "-framework CoreText")

# --- The example. matrix.h uses @import and Metal, so the .cpp is compiled as Objective-C++.
if(RENDERER_EXAMPLE)
    add_executable(example main.cpp)
    set_source_files_properties(main.cpp PROPERTIES LANGUAGE OBJCXX)
    target_compile_options(example PRIVATE -fobjc-arc)
    target_link_libraries(example PRIVATE renderer)
endif()
