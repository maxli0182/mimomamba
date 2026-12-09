"""Optional pure-PyTorch execution optimizations (post-paper).

Nothing here changes the model mathematics.  The vectorized scan only
reassociates the B/C polynomial terms over the sequence; the CUDA Graph
wrapper replays the exact same scan for a fixed (batch, length) shape.
"""

from .graph import ScanGraph, enable_cuda_graphs
from .scan_vectorized import coeff_scan_vectorized

__all__ = ["ScanGraph", "coeff_scan_vectorized", "enable_cuda_graphs"]
