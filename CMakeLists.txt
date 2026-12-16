cmake_minimum_required(VERSION 3.24)
project(mri2tet LANGUAGES CXX)

# Pinned CGAL snapshot (a 6.1.4-dev commit). Replace with a release tag once
# CGAL ships the fix. Keep in sync with CGAL_REF in pixi.toml.
set(MRI2TET_CGAL_REF "e168dd602ccb3058227165a029e2998859155de8"
    CACHE STRING "CGAL commit, tag, or branch downloaded when CGAL_DIR is not set")
option(MRI2TET_FETCH_CGAL
       "Download CGAL at MRI2TET_CGAL_REF unless CGAL_DIR is set" ON)

if(MRI2TET_FETCH_CGAL AND NOT DEFINED CGAL_DIR AND NOT DEFINED ENV{CGAL_DIR})
  include(FetchContent)
  # CGAL is header-only. SOURCE_SUBDIR points to a nonexistent folder so the
  # sources are extracted but not added as a subproject.
  FetchContent_Declare(
    cgal
    URL "https://github.com/CGAL/cgal/archive/${MRI2TET_CGAL_REF}.tar.gz"
    SOURCE_SUBDIR mri2tet-no-such-subdir
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  FetchContent_MakeAvailable(cgal)
  set(CGAL_DIR "${cgal_SOURCE_DIR}" CACHE PATH "Path to CGAL" FORCE)
endif()

find_package(CGAL REQUIRED)
message(STATUS "Using CGAL ${CGAL_VERSION} from ${CGAL_DIR}")
find_package(TBB REQUIRED)
include(CGAL_TBB_support)
set(PYBIND11_FINDPYTHON ON)
find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_mesh MODULE src/mesh.cpp)
target_compile_features(_mesh PRIVATE cxx_std_17)
target_link_libraries(_mesh PRIVATE CGAL::CGAL CGAL::TBB_support)
install(TARGETS _mesh DESTINATION mri2tet)
install(FILES src/mri2tet/py.typed DESTINATION mri2tet)
