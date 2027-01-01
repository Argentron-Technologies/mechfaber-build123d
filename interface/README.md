<img src="https://raw.githubusercontent.com/Argentron-Technologies/MechFaber.CadKernel/main/docs/icon.png" width="96" alt="MechFaber">

# mechfaber-cad-kernel

One Python interface to B-rep CAD kernels. This package has no kernel in it. Install an adapter with it:

```sh
pip install mechfaber-cad-kernel mechfaber-cad-solidcore
```

With one adapter installed, that one is used. With several, name one in the environment variable
`MECHFABER_CAD_KERNEL`, or call `mechfaber_cad_kernel.select("<id>")` before the first shape is made. A process
works on one kernel.

Licensed under the LGPL 2.1. Part of mechfaber-build123d, whose `docs/adding-a-kernel.md` says how to add a kernel.
