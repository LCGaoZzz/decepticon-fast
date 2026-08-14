"""Test/benchmark data generation for decepticon-fast.

Adapted from the campaign generator: gene symbols are sampled from the
gencode.v22 table shipped inside the package (75% protein_coding, 25%
other categories so select.gene.type has something to drop); cell subtype
names are the real DECEPTICONx shipped B-cell signature matrix columns;
counts are negative-binomial simulated with per-type markers and per-cell
library-size variation; bulk is a pseudo-bulk mixture plus a few outlier
genes so filter.bulk.outlier has something to bite on.
"""
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent / "data"

# preset -> (n_genes, n_cells, n_types, n_bulk)
PRESETS = {"S": (5000, 1000, 5, 8), "M": (18000, 4000, 8, 30),
           "L": (22000, 10000, 10, 50)}

# real subtype names lifted from the DECEPTICONx shipped B_BayesPrism
# signature matrix (column header order preserved)
B_SUBTYPES = [
    "B.c16.PC.IGHG", "B.c17.PC.IGHA", "B.c04.classical.Bm.TXNIP",
    "B.c06.Bm.stress.response", "B.c05.classical.Bm.GPR183",
    "B.c18.early.PC.MS4A1low", "B.c01.Bn.TCL1A", "B.c07.Bm.IFN.response",
    "B.c11.pre.GC", "B.c02.Bn.NR4A2", "B.c08.ABC.FCRL4",
    "B.c19.early.PC.LTB", "B.c15.cycling.ASC", "B.c09.ABC.FGR",
    "B.c14.Bm.activated.cycling", "B.c03.Bn.IFN.response",
    "B.c12.Bgc.LZ.like", "B.c13.Bgc.DZ.like", "B.c10.Bm.TCL1A",
    "B.c20.early.PC.RGS13",
]


def real_gene_symbols(n, seed=0):
    """Sample n distinct gene symbols from the packaged gencode.v22 table."""
    gtab = pd.read_csv(DATA / "gencode.v22.broad.category.txt", sep="\t",
                       header=None, usecols=[4, 8], names=["sym", "cat"],
                       dtype=str)
    # dedupe keeping first occurrence (R match() semantics use first match)
    gtab = gtab.drop_duplicates(subset="sym", keep="first")
    pc = gtab[gtab["cat"] == "protein_coding"]["sym"].to_numpy()
    other = gtab[gtab["cat"] != "protein_coding"]["sym"].to_numpy()
    rng = np.random.default_rng(seed)
    # 75% protein-coding, 25% other categories: exercises select.gene.type
    npc = int(n * 0.75)
    syms = np.concatenate([
        rng.choice(pc, size=npc, replace=False),
        rng.choice(other, size=n - npc, replace=False),
    ])
    return syms


def real_subtypes(k, seed=0):
    rng = np.random.default_rng(seed)
    if k <= len(B_SUBTYPES):
        return B_SUBTYPES[:k]
    return [f"{B_SUBTYPES[i % len(B_SUBTYPES)]}.rep{j}"
            for j, i in enumerate(rng.permutation(len(B_SUBTYPES))[:k])]


def simulate(n_genes, n_cells, n_types, n_bulk, seed=42):
    rng = np.random.default_rng(seed)
    genes = real_gene_symbols(n_genes, seed=seed)
    types = real_subtypes(n_types, seed=seed + 1)

    # per-type base expression (lognormal over genes), markers boosted
    base = rng.lognormal(mean=-1.2, sigma=1.4, size=(n_genes, n_types))
    for t in range(n_types):
        markers = rng.choice(n_genes, size=max(20, n_genes // (8 * n_types)),
                             replace=False)
        base[markers, t] *= rng.uniform(8, 40, size=len(markers))

    # unbalanced cell counts per type (realistic TME proportions)
    props = rng.dirichlet(np.full(n_types, 0.6) * 2.0)
    counts_per_type = rng.multinomial(n_cells, props)
    labels = np.concatenate([np.full(c, t) for t, c in enumerate(counts_per_type)])
    cell_names = [f"cell_{i:06d}" for i in range(n_cells)]
    colnames = np.array([types[t] for t in labels])

    # NB counts: libsize lognormal per cell
    libsize = rng.lognormal(mean=8.7, sigma=0.45, size=n_cells)  # ~6000 reads
    mu = base[:, labels] * (libsize / 8000.0)[None, :]
    # gamma-poisson => NB; keep memory in check by sampling in blocks
    X = np.empty((n_genes, n_cells), dtype=np.float64)
    block = 512
    for s in range(0, n_cells, block):
        e = min(s + block, n_cells)
        r = 30.0  # NB dispersion (size)
        g = rng.gamma(shape=r, scale=mu[:, s:e] / r)
        X[:, s:e] = rng.poisson(g).astype(np.float64)
    # drop all-zero cells (estimate_size_factors would fail on them)
    tot = X.sum(axis=0)
    keep = tot > 0
    X, colnames, cell_names = X[:, keep], colnames[keep], [c for c, k in zip(cell_names, keep) if k]

    # bulk: pseudo-bulk mixtures of the simulated cells + outlier genes
    bulk = np.empty((n_genes, n_bulk), dtype=np.float64)
    for b in range(n_bulk):
        pick = rng.integers(0, X.shape[1], size=400)
        mix = rng.dirichlet(np.full(n_types, 1.0))
        w = np.array([mix[t] for t in labels[pick]]) / 400.0
        bulk[:, b] = rng.poisson((X[:, pick] * w[None, :]).sum(axis=1) * 50.0)
    # a few high-expression outlier genes in >10% of samples (exercises the filter)
    out_g = rng.choice(n_genes, size=40, replace=False)
    out_s = rng.choice(n_bulk, size=max(4, n_bulk // 5), replace=False)
    bulk[np.ix_(out_g, out_s)] += bulk.max() * 3.0

    bulk_names = [f"bulk_{b:04d}" for b in range(n_bulk)]
    return (pd.DataFrame(X, index=genes, columns=cell_names),
            pd.Series(colnames, index=pd.Index(cell_names), name="subtype"),
            pd.DataFrame(bulk, index=genes, columns=bulk_names))


def make_test_data(preset="S", seed=None, path=None):
    """Generate a realistic (sc, labels, bulk) triple.

    preset: "S" (5k genes x 1k cells x 5 types x 8 bulk),
            "M" (18k x 4k x 8 x 30), "L" (22k x 10k x 10 x 50).
    seed:   RNG seed; default 7 for S and 42 for M/L (campaign baselines).
    path:   optional .npz path; when given the data is ALSO saved there in
            the campaign layout (sc/sc_genes/sc_cells/labels/bulk/
            bulk_genes/bulk_samples) for reuse by benchmarks/bench.py.

    Returns (sc, labels, bulk): sc and bulk are genes x cells / genes x
    samples float64 DataFrames; labels is a Series indexed by cell names.
    """
    if preset not in PRESETS:
        raise ValueError(f"preset must be one of {sorted(PRESETS)}, got {preset!r}")
    if seed is None:
        seed = 7 if preset == "S" else 42
    n_genes, n_cells, n_types, n_bulk = PRESETS[preset]
    sc, labels, bulk = simulate(n_genes, n_cells, n_types, n_bulk, seed=seed)
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            sc=sc.to_numpy(dtype=np.float64),
            sc_genes=np.array(sc.index, dtype=object),
            sc_cells=np.array(sc.columns, dtype=object),
            labels=np.array(labels.to_numpy(), dtype=object),
            bulk=bulk.to_numpy(dtype=np.float64),
            bulk_genes=np.array(bulk.index, dtype=object),
            bulk_samples=np.array(bulk.columns, dtype=object))
    return sc, labels, bulk
