# hpxfftw3

Distributed Fourier transforms using HPX 2 tasks and localities over
the MPI parcelport. The library uses no direct MPI calls. The integrated
build excludes the FFTW MPI, pthreads and OpenMP backends. The stock
comparison executable uses MPI and pthreads.

## Source layout and licensing

| Directory | Contents | License |
|---|---|---|
| [boost](boost/) | Independent HPX transpose, scheduler and runtime helpers | [Boost Software License 1.0](boost/LICENSE_1_0.txt) |
| [fftw](fftw/) | Unmodified [FFTW](https://github.com/FFTW/fftw3) submodule at `a7b679c528330cf6258253d6dcf5ec90552e6c93` | GPL-2.0-or-later with file-specific notices |
| [integration](integration/) | FFTW thread adapter and build-time patch | GPL-2.0-or-later |
| [hpx](hpx/) | FFTW planner, public bindings, tests, examples and benchmarks | GPL-2.0-or-later subject to individual notices |

The **combined library** is distributed under GPL-2.0-or-later. See
[license boundaries](hpx/LICENSING.md), [COPYING](COPYING) and [COPYRIGHT](COPYRIGHT).
To use the independent HPX code without FFTW, copy just [boost/](boost/)
and follow its [standalone instructions](boost/README.md).

## Obtain the sources

The ZIP includes the pinned FFTW checkout and the verified FFTW 3.3.11
archive in `dist/` for code generation. Build directly after extraction.
To recover the Git repositories from a ZIP with a `history/` directory,
run `bash history/restore.sh /path/to/new/checkout`. Choose a new directory.
This uses local bundles and needs no network access.

For a Git checkout without the bundled sources, initialize the submodule
and fetch the codelets once. The second command accepts an optional local
path to the upstream tarball. CMake also accepts `-DFFTW_ARCHIVE=/path/to/fftw-3.3.11.tar.gz`.

```sh
git submodule update --init --recursive
./hpx/prepare-codelets.sh
```

CMake copies upstream sources into the build tree, applies
[integration/fftw.patch](integration/fftw.patch) there, and imports only the
missing codelets and Fortran interfaces. The submodule stays clean. The
build needs CMake 3.18+, C++20, Bash, GNU patch, GNU tar and sha256sum.
The upstream Autotools build inside `fftw/` is unchanged.

## Build and test

Use HPX 2 built with the matching MPI compiler and launcher. Enable the
MPI parcelport and turn off TCP and allocator caching. The example points
to the installation on MrCharlie. Set `HPX_DIR` to the matching prefix
on your machine. See [HPX build instructions](hpx/benchmark/README.md#measuring-allocator-retention)
for the runtime patches used in the benchmarks. Select SIMD options for the target CPU.

```sh
export HPX_DIR="$HOME/local/hpx-2.0.0-mpi-nocache-fft-index/lib/cmake/HPX"
cmake -S . -B build -DHPX_DIR="$HPX_DIR" -DCMAKE_BUILD_TYPE=Release \
  -DENABLE_SSE2=ON -DENABLE_AVX2=ON -DCMAKE_INSTALL_PREFIX="$PWD/build/install"
cmake --build build --parallel 4
ctest --test-dir build -R '^hpx_' --output-on-failure --no-tests=error
cmake --install build
```

Read the [API and launch guide](hpx/README.md), the
[example](hpx/example/main.cpp) and the [benchmark guide](hpx/benchmark/README.md).
Set `HPXFFTW_PEER_KIB=0` on all localities before planning for the
single-buffer transpose. The default budget permits up to 1 MiB of extra
receive storage per plan per locality for eligible two- or four-way exchanges.
