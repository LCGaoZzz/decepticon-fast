"""Correctness tests: package API vs the packaged pure-Python oracle
(bit-exact), plus structural anchors of the three signature matrices
validated in the campaign against the 18 shipped DECEPTICONx matrices."""
import numpy as np
import pandas as pd
import pytest

import decepticon_fast as pkg
from decepticon_fast import _python_fallback as oracle


@pytest.fixture(scope="module")
def data_S():
    return pkg.make_test_data("S")


@pytest.fixture(scope="module")
def outputs(data_S):
    sc, labels, bulk = data_S
    meta = labels.to_frame("subtype")
    return {
        "package": {
            "bayesprism": pkg.bayesprism_base(bulk, sc, labels),
            "monocle3": pkg.monocle3_base(sc, meta),
            "music2": pkg.music2_base(sc, bulk, labels),
        },
        "oracle": {
            "bayesprism": oracle.bayesprism_base(bulk, sc, labels),
            "monocle3": oracle.monocle3_base(sc, meta),
            "music2": oracle.music2_base(sc, bulk, labels),
        },
    }


# ------------------------------------------------- native vs oracle bit-exact
@pytest.mark.parametrize("method", ["bayesprism", "monocle3", "music2"])
def test_bit_exact_vs_oracle(outputs, method):
    if pkg.get_backend() != "rust":
        pytest.skip("native (rust) backend not importable in this process")
    r = outputs["oracle"][method]
    c = outputs["package"][method]
    assert list(r.index) == list(c.index), "row (gene) order mismatch"
    assert list(r.columns) == list(c.columns), "column (type) order mismatch"
    max_abs_err = float(np.abs(r.to_numpy() - c.to_numpy()).max())
    assert max_abs_err == 0.0, f"{method}: max_abs_err {max_abs_err!r} != 0.0"


# ------------------------------------------------------- column order anchors
def test_column_orders(data_S, outputs):
    sc, labels, bulk = data_S
    first_appearance = list(pd.Index(labels.loc[sc.columns]).unique())
    out = outputs["package"]
    assert list(out["bayesprism"].columns) == first_appearance
    assert list(out["music2"].columns) == first_appearance
    assert list(out["monocle3"].columns) == sorted(first_appearance)


# ------------------------------------------------------ structural anchors
def test_bayesprism_anchor(data_S, outputs):
    """BayesPrism columns sum to 1 with the 1e-8 pseudo.min floor."""
    bp = outputs["package"]["bayesprism"]
    arr = bp.to_numpy()
    colsums = arr.sum(axis=0)
    assert np.allclose(colsums, 1.0, atol=1e-9), \
        f"colsums [{colsums.min()!r}, {colsums.max()!r}] != 1"
    # floor: no value below pseudo_min (1e-8); on integer count data the
    # floored types attain exactly 1e-8 and plain ratios stay above it
    assert arr.min() >= 1e-8, arr.min()
    if (arr.min() <= 1e-8 + 1e-15):
        assert arr.min() == 1e-8  # floor attained at the exact value


def test_monocle3_anchor(data_S, outputs):
    """Monocle3 column sums equal the geometric-mean library size
    exp(mean(log T_j)) -- an identity of the size-factor construction."""
    sc, labels, bulk = data_S
    mo = outputs["package"]["monocle3"]
    X = sc.to_numpy(dtype=np.float64)
    gm = np.exp(np.mean(np.log(X.sum(axis=0))))
    colsums = mo.to_numpy().sum(axis=0)
    assert np.allclose(colsums, gm, rtol=1e-9), \
        f"colsums deviate from geomean libsize {gm!r}"


def test_music2_anchor(data_S, outputs):
    """MuSiC2 column sums equal the SCALAR M.S times the per-type marker
    fraction (wrapper semantics: scalar M.S, not per-type cell sizes)."""
    sc, labels, bulk = data_S
    mu = outputs["package"]["music2"]
    D = mu.to_numpy()
    X = sc.to_numpy(dtype=np.float64)
    labels_ix = pd.Index(labels.loc[sc.columns])
    per_type_sum = {c: X[:, np.asarray(labels_ix == c)].sum() for c in mu.columns}
    per_type_n = {c: int(np.asarray(labels_ix == c).sum()) for c in mu.columns}
    S_vec = np.array([per_type_sum[c] / per_type_n[c] for c in mu.columns])
    S_vec = np.where(S_vec == 0, np.nan, S_vec)
    M_S = np.nanmean(S_vec)
    marker_mask = sc.index.isin(mu.index)
    for k, ct in enumerate(mu.columns):
        mask = np.asarray(labels_ix == ct)
        frac = X[np.ix_(marker_mask, mask)].sum() / X[:, mask].sum()
        expect = M_S * frac
        got = D[:, k].sum()
        assert abs(got - expect) <= 1e-8 * max(1.0, abs(expect)), \
            f"{ct}: colsum {got!r} != M.S*marker_frac {expect!r}"
