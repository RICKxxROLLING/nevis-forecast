"""Read WRF/WPS netCDF whichever format it is in.

WPS (geo_em, met_em) writes netCDF classic; WRF 4 built against netCDF-4
writes HDF5-based netCDF-4 unless told otherwise. h5py reads the second,
scipy the first (versions 1 and 2, which is what WPS and WRF write), so no
netCDF library is needed on the Python side.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

HDF5_SIGNATURE = b"\x89HDF\r\n\x1a\n"


class NcFile:
    """`f[name]` returns the whole variable as an array; `f.attrs` the
    global attributes; `name in f` works. Use as a context manager."""

    def __init__(self, path: str | Path):
        path = Path(path)
        with path.open("rb") as fh:
            head = fh.read(8)
        if head == HDF5_SIGNATURE:
            import h5py

            self._h5 = h5py.File(path, "r")
            self._nc = None
            self.attrs = {k: _plain(v) for k, v in self._h5.attrs.items()}
        elif head[:3] == b"CDF":
            from scipy.io import netcdf_file

            self._h5 = None
            self._nc = netcdf_file(path, "r", mmap=False)
            self.attrs = {k: _plain(v) for k, v in self._nc._attributes.items()}
        else:
            raise ValueError(f"{path.name}: not a netCDF file")

    def __contains__(self, name: str) -> bool:
        return name in (self._h5 if self._h5 is not None else self._nc.variables)

    def __getitem__(self, name: str) -> np.ndarray:
        if self._h5 is not None:
            return self._h5[name][()]
        return np.array(self._nc.variables[name].data)

    def shape(self, name: str) -> tuple[int, ...]:
        return tuple(self._h5[name].shape if self._h5 is not None else self._nc.variables[name].shape)

    def close(self) -> None:
        (self._h5 or self._nc).close()

    def __enter__(self) -> "NcFile":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _plain(v):
    if isinstance(v, bytes):
        return v.decode(errors="replace")
    a = np.asarray(v)
    return a.item() if a.size == 1 else a
