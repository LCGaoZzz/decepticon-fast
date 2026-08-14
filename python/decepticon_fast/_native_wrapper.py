"""Native (Rust/pyo3) backend wrapper for decepticon-fast.

Adapted from the campaign champion wrapper (rust_full_stack_v3): a thin
pandas host around decepticon_fast._native.{bayesprism,monocle3,music2}_v3.
The v3 path stores the resident sc matrix as f32 (exactly representable
integer counts only; guarded, with an automatic bit-identical f64
fallback) and memoises label alignment on object identity, mirroring the
caches inside the extension.

Semantics and numerical behaviour are identical to _python_fallback.py
(the oracle): bit-exact outputs, first-appearance / sorted column orders
per method, and the R cleanup/select/outlier/norm pipelines.
"""
from pathlib import Path
import numpy as np
import pandas as pd

from . import _native

# Package-bundled annotation tables (genelist.<species>.new.txt,
# gencode.v22.broad.category.txt). Pointing the extension here on import
# means the first (and every later) call resolves annotations without any
# user setup; set_data_dir() may be called again to use custom tables.
DATA = Path(__file__).resolve().parent / "data"
_native.set_data_dir(str(DATA))

# (id(labels_obj), id(sc)) -> ((strong refs), label list)
_LAB_CACHE = {}
_LAB_CAP = 64


def clear_caches():
    """Drop the extension caches and this module's label-alignment cache."""
    _native.clear_caches()
    _LAB_CACHE.clear()


def _labels_list(cell_type_labels, sc):
    """Label alignment cached on object identity (strong refs pin the ids;
    length revalidated per hit)."""
    key = (id(cell_type_labels), id(sc))
    e = _LAB_CACHE.get(key)
    if e is not None:
        refs, lab = e
        if len(lab) == len(sc.columns):
            return lab
    lab = [str(v) for v in cell_type_labels.loc[sc.columns].to_numpy()]
    _LAB_CACHE[key] = ((cell_type_labels, sc), lab)
    if len(_LAB_CACHE) > _LAB_CAP:
        _LAB_CACHE.clear()
    return lab


def _meta_labels(cell_metadata, sc):
    """monocle3 variant: first column of the meta frame."""
    key = (id(cell_metadata), id(sc))
    e = _LAB_CACHE.get(key)
    if e is not None:
        refs, lab = e
        if len(lab) == len(sc.columns):
            return lab
    lab = [str(v) for v in
           cell_metadata.iloc[:, 0].astype(str).loc[sc.columns].to_numpy()]
    _LAB_CACHE[key] = ((cell_metadata, sc), lab)
    if len(_LAB_CACHE) > _LAB_CAP:
        _LAB_CACHE.clear()
    return lab


# ---------------------------------------------------------------- BayesPrism
def bayesprism_base(bk, sc, cell_type_labels, species="hs",
                    input_type="count.matrix",
                    gene_group=("Rb", "Mrp", "other_Rb", "chrM", "MALAT1",
                                "chrX", "chrY"),
                    gene_type="protein_coding",
                    outlier_cut=0.01, outlier_fraction=0.1,
                    pseudo_min=1e-8):
    X = sc.to_numpy(dtype=np.float64)  # zero-copy F-order borrow
    BK = bk.to_numpy(dtype=np.float64)
    phi_t, gene_shared, uniq = _native.bayesprism_v3(
        X, sc.index, BK, bk.index, _labels_list(cell_type_labels, sc),
        list(gene_group), str(gene_type), float(outlier_cut),
        float(outlier_fraction), float(pseudo_min), str(species))
    return pd.DataFrame(phi_t, index=pd.Index(gene_shared),
                        columns=pd.Index(uniq))


# ------------------------------------------------------------------ Monocle3
def monocle3_base(sc, cell_metadata):
    X = sc.to_numpy(dtype=np.float64)
    out, levels = _native.monocle3_v3(X, _meta_labels(cell_metadata, sc))
    return pd.DataFrame(out, index=pd.Index(sc.index),
                        columns=pd.Index(levels))


# ------------------------------------------------------------------- MuSiC2
def music2_base(sc, bulk, cell_type_labels, expr_low=20, markers=None):
    X = sc.to_numpy(dtype=np.float64)
    BK = bulk.to_numpy(dtype=np.float64)
    d, ids, uniq = _native.music2_v3(
        X, sc.index, BK, bulk.index, _labels_list(cell_type_labels, sc),
        None if markers is None else pd.Index(markers).tolist())
    return pd.DataFrame(d, index=pd.Index(ids), columns=pd.Index(uniq))
