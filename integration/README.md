# FFTW integration

The [thread adapter](hpx.cpp) and [patch](fftw.patch) are covered by the
[GNU GPL, version 2 or later](../COPYING). See the upstream [copyright notice](../COPYRIGHT).
The adapter runs FFTW loop work on the existing HPX runtime. The patch
adds the CMake targets and thread dispatch hooks required by this backend.
The patch is applied to copies of six files in the build directory. Keep
the submodule unchanged when updating the patch. Recheck a clean build
and the precision tests whenever changing the pin.

The core HPX transpose and runtime helpers are independent of these FFTW
bindings and are separately licensed in [boost](../boost/).
