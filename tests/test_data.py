"""Tests for decepticon_fast.make_test_data."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import decepticon_fast as pkg
from decepticon_fast import _testdata


def _gencode_symbols():
    g = pd.read_csv(_testdata.DATA / "gencode.v22.broad.category.txt",
                    sep="\t", header=None, usecols=[4], names=["sym"],
                    dtype=str)
    return set(g["sym"])


def test_shapes_and_types():
    sc, labels, bulk = pkg.make_test_data("S", seed=11)
    assert isinstance(sc, pd.DataFrame) and isinstance(bulk, pd.DataFrame)
    assert isinstance(labels, pd.Series)
    g, c = sc.shape
    assert (g, c, bulk.shape) == (5000, 1000, (5000, 8))
    assert labels.index.equals(sc.columns)
    assert list(labels.index) == list(sc.columns)
    assert bulk.index.equals(sc.index)


def test_real_gene_symbols():
    sc, labels, bulk = pkg.make_test_data("S", seed=11)
    syms = _gencode_symbols()
    inter = set(sc.index) & syms
    assert len(inter) > 0, "generated genes do not intersect gencode symbols"
    # the generator samples from the table: (nearly) all genes come from it
    assert len(inter) >= 0.9 * sc.shape[0]


def test_no_all_zero_cells():
    sc, labels, bulk = pkg.make_test_data("S", seed=11)
    totals = sc.to_numpy().sum(axis=0)
    assert (totals > 0).all(), "all-zero cells present (monocle3 would fail)"


def test_labels_are_real_subtypes():
    sc, labels, bulk = pkg.make_test_data("S", seed=11)
    assert labels.nunique() == 5
    known = set(_testdata.B_SUBTYPES)
    assert set(labels.unique()) <= known


def test_determinism_and_seed_variation():
    a = pkg.make_test_data("S", seed=5)[0].to_numpy()
    b = pkg.make_test_data("S", seed=5)[0].to_numpy()
    c = pkg.make_test_data("S", seed=6)[0].to_numpy()
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_npz_roundtrip(tmp_path):
    p = tmp_path / "data.npz"
    sc, labels, bulk = pkg.make_test_data("S", seed=13, path=p)
    assert p.exists()
    z = np.load(p, allow_pickle=True)
    assert np.array_equal(z["sc"], sc.to_numpy())
    assert list(z["sc_genes"]) == list(sc.index)
    assert list(z["sc_cells"]) == list(sc.columns)
    assert list(z["labels"]) == list(labels.to_numpy())
    assert np.array_equal(z["bulk"], bulk.to_numpy())
    assert list(z["bulk_genes"]) == list(bulk.index)


def test_bad_preset_rejected():
    with pytest.raises(ValueError):
        pkg.make_test_data("XL")
