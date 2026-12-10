Building and running with SYCL
==============================

The SYCL implementation is a work in progress.

Besides the CPU and the CUDA implementations, CCTag has a portable implementation written in `SYCL <https://www.khronos.org/sycl/>`_ and compiled with `AdaptiveCpp <https://github.com/AdaptiveCpp/AdaptiveCpp>`_.
The same build runs on the CPU and on GPUs, and the device is picked when the program starts.
Its sources are in :code:`src/cctag/portable`.

Requirements for SYCL
~~~~~~~~~~~~~~~~~~~~~

On top of the dependencies listed in :ref:`Building the library`:

* `AdaptiveCpp <https://github.com/AdaptiveCpp/AdaptiveCpp>`_ >= 25.10, with the backend of every kind of device to run on: OpenMP for the CPU, CUDA for NVIDIA GPUs, HIP for AMD GPUs, and Level Zero or OpenCL for Intel GPUs

* LLVM and Clang for AdaptiveCpp, which compiles the SYCL sources, written in C++23, with that Clang. The rest of CCTag builds with the usual compiler

Building CCTag with SYCL
~~~~~~~~~~~~~~~~~~~~~~~~

The SYCL implementation replaces the CUDA one, so :code:`CCTAG_WITH_CUDA`, which is on by default, has to be turned off:

.. code:: shell

    cmake -S . -B build \
        -DCMAKE_BUILD_TYPE=Release \
        -DCCTAG_WITH_CUDA=OFF \
        -DCCTAG_WITH_SYCL=ON \
        -DAdaptiveCpp_DIR=/opt/acpp/lib/cmake/AdaptiveCpp
    cmake --build build -j `nproc`

:code:`AdaptiveCpp_DIR` is only needed when AdaptiveCpp is not installed in a system folder.

Only the sources in :code:`src/cctag/portable/sycl` are compiled as SYCL, so the rest of CCTag, and programs linking to it, are compiled with the usual C++ compiler.
AdaptiveCpp compiles the kernels once into a generic intermediate form, and translates them for the device the first time they run.
So one build runs on every device whose backend AdaptiveCpp was built with, and no device or GPU architecture is chosen at build time.

Docker image with SYCL
++++++++++++++++++++++

:code:`Dockerfile_sycl` follows the steps above on Ubuntu 24.04: it installs the dependencies, builds AdaptiveCpp with the OpenMP and CUDA backends, and builds and installs CCTag with SYCL into :code:`/usr/local`.
The parameter :code:`CUDA_TAG` selects the version of the `nvidia/cuda <https://hub.docker.com/r/nvidia/cuda/>`_ base image, 12.8.1 by default.

.. code:: shell

    docker build --tag cctag:sycl -f Dockerfile_sycl .

The image runs on the CPU as it is, and on an NVIDIA GPU when the container gets it, which needs the `NVIDIA Container Toolkit <https://docs.nvidia.com/datacenter/cloud-native/>`_:

.. code:: shell

    docker run -it --gpus all cctag:sycl


Running with SYCL
~~~~~~~~~~~~~~~~~

A program detects markers with SYCL by calling :cpp:func:`cctag::cctagDetection()` from :code:`cctag/ICCTag.hpp` (see :ref:`Detection`) on a library built with :code:`CCTAG_WITH_SYCL`.
Nothing changes in the code of the program.

The first detection on a pipe prints the device it runs on:

.. code:: shell

    SYCL device: NVIDIA GeForce RTX 4090

Selecting the device
++++++++++++++++++++

AdaptiveCpp picks a GPU when it finds one, and otherwise the CPU.
The environment variable :code:`ACPP_VISIBILITY_MASK` restricts which backends it looks at, though the OpenMP backend is always active:

.. code:: shell

    # On the CPU, through OpenMP
    ACPP_VISIBILITY_MASK=omp ./my_program
    # On an NVIDIA GPU, through CUDA
    ACPP_VISIBILITY_MASK=cuda ./my_program
    # On an AMD GPU, through HIP
    ACPP_VISIBILITY_MASK=hip ./my_program

The other backends are :code:`ze` for Level Zero and :code:`ocl` for OpenCL, and several can be listed, separated by :code:`;`.

On the CPU, the kernels run on the threads of the OpenMP runtime, which :code:`OMP_NUM_THREADS` controls.
