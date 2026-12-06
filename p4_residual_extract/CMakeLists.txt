cmake_minimum_required(VERSION 3.16)
project(p4_residual_extract LANGUAGES CXX)

set(LLAMA_CPP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../vendor/llama.cpp" CACHE PATH "Vendored llama.cpp source directory")
set(LLAMA_BUILD_DIR "${LLAMA_CPP_DIR}/build" CACHE PATH "Existing llama.cpp build directory")

find_path(LLAMA_INCLUDE_DIR llama.h
    PATHS "${LLAMA_CPP_DIR}/include"
    NO_DEFAULT_PATH
    REQUIRED)
find_path(GGML_INCLUDE_DIR ggml.h
    PATHS "${LLAMA_CPP_DIR}/ggml/include"
    NO_DEFAULT_PATH
    REQUIRED)
find_library(LLAMA_LIBRARY
    NAMES llama
    PATHS "${LLAMA_BUILD_DIR}/bin" "${LLAMA_BUILD_DIR}/lib" "${LLAMA_BUILD_DIR}/lib64"
    NO_DEFAULT_PATH
    REQUIRED)

add_executable(p4-residual-extract p4_residual_extract.cpp)
target_compile_features(p4-residual-extract PRIVATE cxx_std_17)
target_include_directories(p4-residual-extract PRIVATE
    "${LLAMA_INCLUDE_DIR}"
    "${GGML_INCLUDE_DIR}"
    "${LLAMA_CPP_DIR}/vendor")
target_link_libraries(p4-residual-extract PRIVATE "${LLAMA_LIBRARY}")

get_filename_component(LLAMA_LIBRARY_DIR "${LLAMA_LIBRARY}" DIRECTORY)
set_target_properties(p4-residual-extract PROPERTIES
    BUILD_RPATH "${LLAMA_LIBRARY_DIR}"
    INSTALL_RPATH "${LLAMA_LIBRARY_DIR}")
