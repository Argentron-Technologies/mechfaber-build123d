"""The compiled module of the kernel adapter in use.

Importing this module gives the adapter's own module, so code written on ``mechfaber_cad_kernel._native`` names no
kernel and calls it with nothing in between.
"""
import sys

from . import registry

sys.modules[__name__] = registry.module()
