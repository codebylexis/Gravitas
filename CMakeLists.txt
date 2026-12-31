# Inspired by this project https://github.com/andystanton/glfw-skeleton

cmake_minimum_required(VERSION 3.16)
project(N-body LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(GRAVITAS_BUILD_TOOLS "Build the program that generates the README figures" OFF)

#
# Dependencies
#
include(FetchContent)

set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)

# glad still declares compatibility with CMake 3.0, which CMake 4 rejects
set(CMAKE_POLICY_VERSION_MINIMUM 3.5)

FetchContent_Declare(glfw GIT_REPOSITORY https://github.com/glfw/glfw.git GIT_TAG 3.4 GIT_SHALLOW TRUE)
FetchContent_Declare(glad GIT_REPOSITORY https://github.com/Dav1dde/glad.git GIT_TAG v0.1.36 GIT_SHALLOW TRUE)
FetchContent_Declare(glm GIT_REPOSITORY https://github.com/g-truc/glm.git GIT_TAG 1.0.1 GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(glfw glad glm)

# Apple's compiler supports OpenMP but does not ship the library. Homebrew installs it
# outside the default search path.
if(APPLE AND NOT DEFINED OpenMP_ROOT AND NOT DEFINED ENV{OpenMP_ROOT})
  execute_process(COMMAND brew --prefix libomp OUTPUT_VARIABLE OpenMP_ROOT
                  OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
endif()
find_package(OpenMP COMPONENTS CXX)
if(NOT OpenMP_CXX_FOUND)
  message(FATAL_ERROR "OpenMP was not found. On macOS, install it with: brew install libomp")
endif()

#
# Everything except main(), shared by the application, the tests and the tools
#
file(GLOB_RECURSE GRAVITAS_SOURCES CONFIGURE_DEPENDS "src/*.cpp")
list(REMOVE_ITEM GRAVITAS_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/src/main.cpp")

add_library(gravitas STATIC ${GRAVITAS_SOURCES})
target_include_directories(gravitas PUBLIC include)
target_link_libraries(gravitas PUBLIC glfw glad glm::glm OpenMP::OpenMP_CXX)
target_compile_definitions(gravitas PUBLIC
  GLFW_INCLUDE_NONE
  GRAVITAS_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/src/shaders")

if(MSVC)
  target_compile_options(gravitas PUBLIC /W4 /utf-8 $<$<CONFIG:Release>:/fp:fast>)
else()
  target_compile_options(gravitas PUBLIC -Wall -Wextra -pedantic
    $<$<CONFIG:Release>:-O3 -march=native -ffast-math>)
endif()

add_executable(${PROJECT_NAME} src/main.cpp)
target_link_libraries(${PROJECT_NAME} PRIVATE gravitas)

#
# Tests: run with ctest
#
include(CTest)
if(BUILD_TESTING)
  add_executable(solver_tests tests/solver_tests.cpp)
  target_link_libraries(solver_tests PRIVATE gravitas)
  foreach(suite forces orbit energy galaxy multipole files gpu)
    add_test(NAME ${suite} COMMAND solver_tests ${suite})
  endforeach()
  set_tests_properties(gpu PROPERTIES SKIP_RETURN_CODE 77)
endif()

if(GRAVITAS_BUILD_TOOLS)
  add_executable(figures tools/figures.cpp)
  target_link_libraries(figures PRIVATE gravitas)
endif()
