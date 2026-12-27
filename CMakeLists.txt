# SPDX-License-Identifier: GPL-2.0-or-later
cmake_minimum_required(VERSION 3.18)
if(NOT DEFINED CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type")
endif()
project(hpxfftw3 LANGUAGES C CXX)

set(upstream "${CMAKE_CURRENT_SOURCE_DIR}/fftw")
set(overlay "${CMAKE_CURRENT_SOURCE_DIR}/integration")
set(staged "${CMAKE_CURRENT_BINARY_DIR}/fftw-src")
set(FFTW_ARCHIVE "${CMAKE_CURRENT_SOURCE_DIR}/dist/fftw-3.3.11.tar.gz" CACHE FILEPATH
    "Verified FFTW 3.3.11 tarball for generated sources")
if(CMAKE_CURRENT_BINARY_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  message(FATAL_ERROR "Use an out-of-source build directory")
endif()
if(NOT EXISTS "${upstream}/kernel/ifftw.h")
  message(FATAL_ERROR "Missing FFTW. Run git submodule update --init --recursive or unpack the complete ZIP.")
endif()
if(NOT EXISTS "${FFTW_ARCHIVE}")
  message(FATAL_ERROR "Run ./hpx/prepare-codelets.sh or set FFTW_ARCHIVE to fftw-3.3.11.tar.gz")
endif()
find_program(PATCH_EXECUTABLE patch REQUIRED)
find_program(BASH_EXECUTABLE bash REQUIRED)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${overlay}/fftw.patch" "${CMAKE_CURRENT_SOURCE_DIR}/hpx/prepare-codelets.sh"
    "${FFTW_ARCHIVE}")

# Keep both the upstream checkout and the source archive read-only. Apply
# the six-file patch to pristine inputs, then update only changed outputs.
set(inputs CMakeLists.txt FFTW3Config.cmake.in threads/threads.h
    threads/dft-vrank-geq1.c threads/rdft-vrank-geq1.c threads/vrank-geq1-rdft2.c)
set(scratch "${CMAKE_CURRENT_BINARY_DIR}/fftw-patch")
foreach(name IN LISTS inputs)
  configure_file("${upstream}/${name}" "${scratch}/${name}" COPYONLY)
endforeach()
execute_process(COMMAND "${PATCH_EXECUTABLE}" --batch --forward --fuzz=0 --silent
    -p1 -i "${overlay}/fftw.patch" WORKING_DIRECTORY "${scratch}" RESULT_VARIABLE rc)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "FFTW integration patch failed. Check the pinned submodule revision.")
endif()
file(COPY "${upstream}/" DESTINATION "${staged}"
    PATTERN ".git*" EXCLUDE PATTERN "build*" EXCLUDE
    REGEX "/(CMakeLists.txt|FFTW3Config.cmake.in|threads/(threads.h|dft-vrank-geq1.c|rdft-vrank-geq1.c|vrank-geq1-rdft2.c))$" EXCLUDE)
foreach(name IN LISTS inputs)
  configure_file("${scratch}/${name}" "${staged}/${name}" COPYONLY)
endforeach()
configure_file("${overlay}/hpx.cpp" "${staged}/threads/hpx.cpp" COPYONLY)
foreach(part IN ITEMS boost hpx)
  if(NOT IS_SYMLINK "${staged}/${part}")
    file(CREATE_LINK "${CMAKE_CURRENT_SOURCE_DIR}/${part}" "${staged}/${part}" SYMBOLIC)
  endif()
endforeach()
execute_process(COMMAND "${BASH_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/hpx/prepare-codelets.sh"
    "${FFTW_ARCHIVE}" "${staged}" RESULT_VARIABLE rc)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "Could not prepare FFTW codelets from ${FFTW_ARCHIVE}")
endif()
enable_testing()
add_subdirectory("${staged}" fftw-build)
