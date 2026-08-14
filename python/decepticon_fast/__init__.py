"""decepticon-fast: fast Python/Rust reimplementation of the three
DECEPTICONx signature-matrix builders.

Public API (identical signatures and R-faithful semantics for all
backends; see _python_fallback.py for the line-by-line semantic notes):

    bayesprism_base(bulk, sc, cell_type_labels, ...) -> DataFrame
    monocle3_base(sc, cell_metadata)                 -> DataFrame
    music2_base(sc, bulk, cell_type_labels, ...)     -> DataFrame
    clear_caches()
    get_backend() -> "rust" | "python"
    make_test_data(preset="S", seed=None, path=None)

Backends:
    - "rust":   native pyo3/rayon extension (decepticon_fast._native),
                selected automatically when the compiled wheel is present.
    - "python": pure numpy/pandas fallback (_python_fallback), used when
                the native extension cannot be imported. Same semantics,
                same bit-exact outputs, ~10-350x slower depending on the
                comparison baseline.
"""
from importlib.metadata import PackageNotFoundError, version as _pkg_version

try:
    __version__ = _pkg_version("decepticon-fast")
except PackageNotFoundError:  # running from a source tree, not installed
    __version__ = "0.1.0"

try:
    from . import _native_wrapper as _impl
    _BACKEND = "rust"
except ImportError:  # no compiled extension: pure-Python fallback
    from . import _python_fallback as _impl
    _BACKEND = "python"

from ._testdata import make_test_data

bayesprism_base = _impl.bayesprism_base
monocle3_base = _impl.monocle3_base
music2_base = _impl.music2_base


def get_backend():
    """Return the active backend: "rust" (native extension) or "python"."""
    return _BACKEND


def clear_caches():
    """Drop all process-level input-derived caches (both backends).

    Contract: the optimized backends assume their inputs (sc/bulk
    DataFrames, label Series) are NOT mutated in place between calls and
    memoise derived quantities keyed on object identity. If you mutate an
    input in place and call again, call clear_caches() first. Also drops
    the annotation-table caches (they are reparsed on the next call).
    """
    _impl.clear_caches()


__all__ = [
    "bayesprism_base",
    "monocle3_base",
    "music2_base",
    "clear_caches",
    "get_backend",
    "make_test_data",
    "__version__",
]
