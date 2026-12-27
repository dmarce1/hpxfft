# License boundaries

The combined FFTW and HPX library is distributed under **GPL-2.0-or-later**.
See [COPYING](../COPYING) and [COPYRIGHT](../COPYRIGHT). The FFTW submodule
retains its own copyright and license notices. Some upstream files have
individual terms, including the public FFTW header.

The independent sources in [boost/](../boost/) may be used separately under
the [Boost Software License 1.0](../boost/LICENSE_1_0.txt). This includes
the HPX transpose implementation, scheduler, memory placement and launchers.
The standalone example uses no FFTW sources or libraries. Keep the Boost
license and file notices when copying those sources. The shared implementation
files also offer GPL-2.0-or-later as an alternative.

The HPX integration in `hpx/`, `integration/hpx.cpp`, the FFTW source
patch and the combined FFTW library remain GPL-2.0-or-later, subject to
individual notices. The permission for the independent HPX code does not
relicense FFTW, its generated codelets or derivative works. The files
ending in `.patch` for HPX itself target the separately licensed HPX runtime.
See the [FFTW license description](https://www.fftw.org/doc/License-and-Copyright.html)
and [section 2 of GPLv2](https://opensource.org/license/gpl-2-0).
