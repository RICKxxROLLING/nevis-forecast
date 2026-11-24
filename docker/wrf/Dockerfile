# WRF 4.6.1 + WPS 4.6.0 for the Phase 3 trial on the PC (docs/PHASE3-WRF.md).
#
# DRAFT — not built yet. WRF's configure scripts are interactive and their
# option numbers shift between releases; expect the first build to need
# fixes. Build on the PC (not in CI): ~30–60 min on the 3800X.
#
#   docker build -t nevis-wrf:4.6 docker/wrf
#
# GNU compilers, OpenMPI (dmpar), netCDF-4, and JasPer 1.900.1 for GRIB2
# in ungrib (the version the official WRF compile tutorial uses).
FROM ubuntu:24.04

ARG WRF_VERSION=4.6.1
ARG WPS_VERSION=4.6.0
ARG JOBS=8
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential gfortran m4 csh tcsh perl file curl ca-certificates git \
        libnetcdf-dev libnetcdff-dev netcdf-bin libhdf5-dev \
        libopenmpi-dev openmpi-bin libpng-dev zlib1g-dev \
        python3 python3-pip python3-venv \
    && rm -rf /var/lib/apt/lists/*

# netCDF C and Fortran live in different prefixes on Ubuntu; WRF wants one.
RUN mkdir -p /opt/netcdf/include /opt/netcdf/lib \
    && ln -s /usr/include/*.mod /usr/include/netcdf*.h /opt/netcdf/include/ 2>/dev/null; \
    ln -s /usr/lib/x86_64-linux-gnu/libnetcdf* /opt/netcdf/lib/ \
    && ln -sf /usr/include/netcdf.inc /opt/netcdf/include/netcdf.inc
ENV NETCDF=/opt/netcdf \
    HDF5=/usr/lib/x86_64-linux-gnu/hdf5/serial \
    WRFIO_NCD_LARGE_FILE_SUPPORT=1

# JasPer 1.900.1 (ungrib GRIB2).
RUN curl -fsSL https://www2.mmm.ucar.edu/wrf/OnLineTutorial/compile_tutorial/tar_files/jasper-1.900.1.tar.gz \
        | tar xz -C /tmp \
    && cd /tmp/jasper-1.900.1 && ./configure --prefix=/opt/jasper && make -j${JOBS} && make install \
    && rm -rf /tmp/jasper-1.900.1
ENV JASPERLIB=/opt/jasper/lib JASPERINC=/opt/jasper/include

# WRF: GNU (gfortran/gcc) dmpar, basic nesting.
RUN curl -fsSL https://github.com/wrf-model/WRF/releases/download/v${WRF_VERSION}/v${WRF_VERSION}.tar.gz \
        | tar xz -C /opt \
    && mv /opt/WRFV${WRF_VERSION} /opt/WRF \
    && cd /opt/WRF \
    && CHOICE=$(./configure </dev/null 2>/dev/null | grep -E 'GNU \(gfortran/gcc\)' | grep -oE '[0-9]+\. *\(dmpar\)' | grep -oE '^[0-9]+' | head -1); \
       echo "WRF configure option: ${CHOICE}"; \
       printf '%s\n1\n' "${CHOICE}" | ./configure \
    && ./compile -j ${JOBS} em_real > compile.log 2>&1; \
    tail -40 compile.log; \
    test -x main/wrf.exe && test -x main/real.exe

# WPS: serial gfortran, linked to the WRF build.
RUN curl -fsSL https://github.com/wrf-model/WPS/archive/refs/tags/v${WPS_VERSION}.tar.gz | tar xz -C /opt \
    && mv /opt/WPS-${WPS_VERSION} /opt/WPS \
    && cd /opt/WPS \
    && CHOICE=$(./configure </dev/null 2>/dev/null | grep -E 'Linux x86_64, gfortran +\(serial\)' | grep -oE '^ *[0-9]+' | head -1 | tr -d ' '); \
       echo "WPS configure option: ${CHOICE}"; \
       printf '%s\n' "${CHOICE}" | WRF_DIR=/opt/WRF ./configure \
    && ./compile > compile.log 2>&1; \
    tail -20 compile.log; \
    test -x geogrid.exe && test -x ungrib.exe && test -x metgrid.exe

ENV PATH=/opt/WRF/main:/opt/WPS:$PATH OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
WORKDIR /work
