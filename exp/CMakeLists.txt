cmake_minimum_required(VERSION 3.14)
project(EditANN CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3")
option(EDITANN_NATIVE "compile with -march=native" OFF)
if(EDITANN_NATIVE)
  add_compile_options(-march=native)
endif()
add_compile_options(-Wall -Wextra)

find_package(OpenMP)

add_library(editann STATIC
  src/common.cpp
  src/dataset.cpp
  src/edit_distance.cpp
  src/io.cpp
  src/oracle.cpp
  src/scaffold.cpp
  src/witness.cpp
  src/graph.cpp
  src/index.cpp
  src/query.cpp
  src/ed_pre.cpp
  src/hnsw_pf.cpp
  src/ge_entry.cpp
  src/nav_dist.cpp
  src/acorn_bl.cpp
  src/lsh_bl.cpp
  src/eval.cpp)
target_include_directories(editann PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_include_directories(editann SYSTEM PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
if(OpenMP_CXX_FOUND)
  target_link_libraries(editann PUBLIC OpenMP::OpenMP_CXX)
endif()

# Optional ACORN baselines: official repo (github.com/stanford-futuredata/ACORN) built
# with its own CMake into <dir>/build (see README). Without it, acorn_* methods are
# unavailable and acorn_bl.cpp compiles to stubs.
set(EDITANN_ACORN_DIR "" CACHE PATH "ACORN source tree (with build/faiss/libfaiss.so)")
if(EDITANN_ACORN_DIR)
  find_library(ACORN_FAISS_LIB faiss PATHS ${EDITANN_ACORN_DIR}/build/faiss NO_DEFAULT_PATH REQUIRED)
  target_compile_definitions(editann PUBLIC EDITANN_WITH_ACORN)
  target_include_directories(editann SYSTEM PRIVATE ${EDITANN_ACORN_DIR})
  target_link_libraries(editann PUBLIC ${ACORN_FAISS_LIB})
  set(CMAKE_BUILD_RPATH ${EDITANN_ACORN_DIR}/build/faiss)
  message(STATUS "ACORN baselines enabled: ${ACORN_FAISS_LIB}")
endif()

foreach(app editann_bench generate_groundtruth make_test_dataset editann_tests dataset_diag query_strata search_diag)
  add_executable(${app} src/apps/${app}.cpp)
  target_link_libraries(${app} PRIVATE editann)
endforeach()

# Optional pgvector baseline client: libpq of a PostgreSQL installation (scripts/run/pgvector_setup.sh).
set(EDITANN_PG_DIR "" CACHE PATH "PostgreSQL installation prefix (with include/libpq-fe.h and lib/libpq.so)")
if(EDITANN_PG_DIR)
  find_library(EDITANN_PQ_LIB pq PATHS ${EDITANN_PG_DIR}/lib NO_DEFAULT_PATH REQUIRED)
  add_executable(pgvector_bench src/apps/pgvector_bench.cpp)
  target_include_directories(pgvector_bench SYSTEM PRIVATE ${EDITANN_PG_DIR}/include)
  target_link_libraries(pgvector_bench PRIVATE editann ${EDITANN_PQ_LIB})
  set_target_properties(pgvector_bench PROPERTIES BUILD_RPATH ${EDITANN_PG_DIR}/lib)
  message(STATUS "pgvector client enabled: ${EDITANN_PQ_LIB}")
endif()

enable_testing()
add_test(NAME editann_tests COMMAND editann_tests --quick)
