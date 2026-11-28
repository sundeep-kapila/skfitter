# External programs

`wb_bridge.py` runs [WannierBerri](https://wannier-berri.org) (GPL-2.0) on a tight-binding model stored in files
(`<seed>_hr.npz`, written by `skfitter export`) and writes its anomalous and spin Hall conductivities as JSON. It is a
separate program: SKFitter never imports it or WannierBerri, but runs it with the same Python interpreter in its own
process (`skfitter wbcheck`) and reads the JSON. It imports only numpy and WannierBerri and is licensed under the
GNU General Public License, version 2 or (at your option) any later version (SPDX: GPL-2.0-or-later); the rest of
SKFitter is AGPL-3.0-or-later. WannierBerri is not distributed with SKFitter: install it yourself
(`pip install wannierberri numba`, release 26 or later; WannierBerri 26.10 needs numba but does not install it) to use `skfitter wbcheck`.
