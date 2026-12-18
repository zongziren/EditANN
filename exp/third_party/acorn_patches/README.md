# ACORN (optional baseline dependency)

Official implementation: https://github.com/stanford-futuredata/ACORN
(Patel et al., SIGMOD 2024, DOI 10.1145/3654923), commit
c259f11cdbec880671658eaa0d8747e2cc9de79d (2025-03-06), MIT license (FAISS fork).
The source is not vendored; it is cloned into exp/build/acorn_src (ignored by git).

Patch `editann_acorn_c259f11.patch` (apply with `git apply` inside the clone):
1. CMakeLists.txt: the unused nlohmann_json include directory is wrapped in
   `$<BUILD_INTERFACE:...>` so that CMake 3.22 can generate the build (the export rule
   otherwise fails; the header include in ACORN.h is commented out upstream).
2. faiss/impl/ACORN.cpp, `hybrid_greedy_update_nearest`: the ACORN-1 two-hop expansion
   at an upper level only expands a neighbor v that has links at that level
   (`levels[v] > level`); without the guard, `neighbor_range(v, level)` reads past v's
   links and segfaulted in our tests. Search semantics are otherwise unchanged.
Known upstream issue not patched: on very small graphs (e.g. n < 200 with M = 8) the
construction (`add_with_locks` -> `greedy_update_nearest`) occasionally reads an invalid
neighbor id and crashes; our test uses n = 1000..3000 with the README parameters.

Build (no sudo; uses the system libblas/liblapack and OpenMP):
    git clone https://github.com/stanford-futuredata/ACORN.git exp/build/acorn_src
    (cd exp/build/acorn_src && git checkout c259f11 && git apply ../../../exp/third_party/acorn_patches/editann_acorn_c259f11.patch)
    cmake -S exp/build/acorn_src -B exp/build/acorn_src/build -DFAISS_ENABLE_GPU=OFF \
          -DFAISS_ENABLE_PYTHON=OFF -DBUILD_TESTING=OFF -DBUILD_SHARED_LIBS=ON -DCMAKE_BUILD_TYPE=Release
    make -C exp/build/acorn_src/build -j 12 faiss
    cmake -B exp/build -S exp -DCMAKE_BUILD_TYPE=Release -DEDITANN_ACORN_DIR=$PWD/exp/build/acorn_src
