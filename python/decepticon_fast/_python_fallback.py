"""Pure numpy/pandas fallback backend for decepticon-fast (the "oracle").

Semantics mirror the R sources line by line:

- BayesPrism_base:  decepticonx R/DECEPTICONx.R + BayesPrism new_prism.R /
  process_input.R (cleanup.genes, select.gene.type, filter.bulk.outlier,
  collapse, norm.to.one).
- Monocle3_base:    decepticonx R/DECEPTICONx.R + monocle3 cell_data_set.R
  (new_cell_data_set -> estimate_size_factors, "mean-geometric-mean-total"),
  utils.R (normalized_counts norm_method="size_only"), cluster_genes.R
  (aggregate_gene_expression -> my.aggregate.Matrix fun="mean").
  NOTE: preprocess_cds / reduce_dimension / cluster_cells (PCA/UMAP/Louvain)
  have no effect on the written output -> dead code, omitted (documented).
- MuSiC2_base:      decepticonx R/DECEPTICONx.R lines 109-207 (pure base R).

Behavioural details preserved on purpose:
- gene.intersect orders follow the same argument order as R's intersect()
- column orders: BayesPrism/MuSiC2 = first appearance over cells;
  Monocle3 = sorted (R as.factor level order)
- select.gene.type matches raw symbols, first match in gencode table wins
- norm.to.one pseudo.min floor of 1e-8 with the all-nonzero-row exception
- MuSiC2 M.S is a SCALAR (mean of per-type mean library sizes, nanmean over
  types); the marker subset keeps the ORIGINAL sc row order. NOTE: this
  matches the DECEPTICONx MuSiC2_base wrapper (R source), NOT the shipped
  signature-matrix txt files, whose per-type column sums vary with type
  (they match the full MuSiC music_basis per-type cell sizes).

Differences from the naive reference port are NON-semantic only:
- Annotation tables (genelist.<species>.new.txt + gencode.v22.broad.category.txt)
  are parsed once and cached at module level; the R package re-reads them
  per call. Values are identical.
- The three sequential gene-row filters of BayesPrism (cleanup.genes,
  exp.cells>=1, select.gene.type) plus the mixture-membership test are
  folded into ONE boolean row mask applied in a single gather. The
  reference's post-collapse zero-gene removal is a no-op: keep2 already
  required >= 1 positive value and counts are non-negative.
- Per-type reductions are single pass: ONE stable permutation of the cells
  into contiguous type segments, then one strided sum per segment.

Numeric exactness vs the naive reference port (and vs the Rust backend):
- All collapsed quantities are sums of integer-valued counts (< 2^53),
  exact in float64 regardless of summation order, so the permuted segment
  sums are bit-identical.
- monocle3 keeps the reference float structure exactly: the FULL matrix is
  divided by the size factors first (same broadcast), and each segment mean
  reduces the same value sequence in the same cell order as the reference's
  norm[:, mask].mean(axis=1) -> bit-identical (the Rust kernel accumulates
  the same quotients in the same strict cell order and ports numpy's
  pairwise summation for the log-mean).
"""
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent / "data"

# ---------------------------------------------------------------- annotations
_ANNOT = {}  # process-level cache


def _gene_list(species):
    key = ("genelist", species)
    if key not in _ANNOT:
        gl = pd.read_csv(DATA / f"genelist.{species}.new.txt", sep="\t",
                         header=None, dtype=str)
        gl[2] = gl[2].str.upper()
        _ANNOT[key] = (gl, set(pd.unique(gl[0])))
    return _ANNOT[key]


def _group_symbols(species, use_ens, group):
    key = ("grp", species, use_ens, group)
    if key not in _ANNOT:
        gl, _ = _gene_list(species)
        col = 1 if use_ens else 2  # ENS branch: col 1 raw; symbol branch: col 2 upper
        _ANNOT[key] = frozenset(gl.loc[gl[0] == group, col])
    return _ANNOT[key]


def _gencode_cat():
    key = ("gencode",)
    if key not in _ANNOT:
        g = pd.read_csv(DATA / "gencode.v22.broad.category.txt", sep="\t",
                        header=None, usecols=[4, 8], names=["sym", "cat"],
                        dtype=str)
        g = g.drop_duplicates(subset="sym", keep="first")
        _ANNOT[key] = g.set_index("sym")["cat"]
    return _ANNOT[key]


def clear_caches():
    """Drop the module-level annotation-table cache (tables are re-read on
    the next call; results are unaffected)."""
    _ANNOT.clear()


def _cleanup_keep_mask(genes, species, gene_group):
    """True for genes NOT in any gene_group category (cleanup.genes)."""
    up = np.char.upper(np.asarray(genes, dtype=str))
    ens_frac = np.mean(np.char.startswith(up, "ENS"))
    if ens_frac > 0.8:
        short = np.asarray([g.split(".")[0] for g in up])
        use_ens = True
    else:
        short = up
        use_ens = False
    _, groups = _gene_list(species)
    short_ix = pd.Index(short)
    drop = np.zeros(len(up), dtype=bool)
    for g in gene_group:
        if g not in groups:
            raise KeyError(g)  # reference: DataFrame[...] KeyError on bad column
        drop |= short_ix.isin(_group_symbols(species, use_ens, g))
    return ~drop


def _gene_type_mask(genes, gene_type):
    cat = _gencode_cat()
    matched = cat.reindex(pd.Index(genes))
    return (matched == gene_type).fillna(False).to_numpy()


def _type_segments(codes, k):
    """Stable permutation of cells into contiguous type segments."""
    order = np.argsort(codes, kind="stable")
    counts = np.bincount(codes, minlength=k)
    starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
    return order, counts, starts


# ---------------------------------------------------------------- BayesPrism
def bayesprism_base(bk, sc, cell_type_labels, species="hs",
                    input_type="count.matrix",
                    gene_group=("Rb", "Mrp", "other_Rb", "chrM", "MALAT1",
                                "chrX", "chrY"),
                    gene_type="protein_coding",
                    outlier_cut=0.01, outlier_fraction=0.1,
                    pseudo_min=1e-8):
    """bk: bulk DataFrame genes x samples; sc: genes x cells;
    cell_type_labels: Series indexed by cell names -> subtype str.
    Returns phi^T as DataFrame genes x types (what DECEPTICONx writes)."""
    genes_sc = pd.Index(sc.index)
    X = sc.to_numpy(dtype=np.float64)

    # combined gene-row mask: cleanup.genes & (>=1 positive cell) &
    # select.gene.type & present in non-outlier bulk genes
    keep = _cleanup_keep_mask(genes_sc, species, gene_group)
    anypos = (X > 0).any(axis=1)  # == (X > 0).sum(axis=1) >= 1
    sel = _gene_type_mask(genes_sc, gene_type)

    # filter.bulk.outlier (bulk side)
    m = bk.to_numpy().T
    mnorm = m / m.sum(axis=1, keepdims=True)
    outlier_idx = (mnorm > outlier_cut).sum(axis=0) / m.shape[0] > outlier_fraction
    mixture_genes = pd.Index(bk.index)[~outlier_idx]

    rows_mask = keep & anypos & sel & genes_sc.isin(mixture_genes)
    gene_shared = genes_sc[rows_mask]
    rows_idx = np.flatnonzero(rows_mask)

    # collapse by cell type (first-appearance order over cells), single pass
    labels = pd.Index(cell_type_labels.loc[sc.columns])
    codes, uniq = pd.factorize(np.asarray(labels, dtype=object))
    k = len(uniq)
    order, counts, starts = _type_segments(codes, k)
    P = X[np.ix_(rows_idx, order)]  # the ONE gather (row filter + permutation)
    collapsed = np.empty((k, len(rows_idx)))
    for i in range(k):
        collapsed[i] = P[:, starts[i]:starts[i] + counts[i]].sum(axis=1)

    # norm.to.one
    G = collapsed.shape[1]
    row_sums = collapsed.sum(axis=1, keepdims=True)
    phi = collapsed / row_sums * (1 - pseudo_min * G) + pseudo_min
    min_val = collapsed.min(axis=1)
    plain = min_val > 0
    if plain.any():
        phi[plain] = collapsed[plain] / row_sums[plain]

    return pd.DataFrame(phi.T, index=gene_shared, columns=pd.Index(uniq))


# ------------------------------------------------------------------ Monocle3
def monocle3_base(sc, cell_metadata):
    """sc: genes x cells counts; cell_metadata: DataFrame indexed by cell
    names, first column = subtype. Returns genes x types (sorted columns)."""
    X = sc.to_numpy(dtype=np.float64)
    total = X.sum(axis=0)
    if (total == 0).any():
        raise ValueError("zero-read cells present; estimate_size_factors fails")
    sfs = total / np.exp(np.mean(np.log(total)))
    sfs[np.isnan(sfs)] = 1.0
    norm = X / sfs[None, :]  # divide first, exactly like the reference
    n_genes = X.shape[0]
    del X

    labels = pd.Index(cell_metadata.iloc[:, 0].astype(str).loc[sc.columns])
    levels = sorted(labels.unique())  # R as.factor -> alphabetical levels
    codes = pd.Index(levels).get_indexer(np.asarray(labels, dtype=object))
    order, counts, starts = _type_segments(codes, len(levels))
    P = norm[:, order]  # one permutation gather; stable -> cell order kept
    del norm
    out = np.empty((n_genes, len(levels)))
    for j, lab in enumerate(levels):
        # same value sequence in the same order as norm[:, mask].mean(axis=1)
        out[:, j] = P[:, starts[j]:starts[j] + counts[j]].mean(axis=1)
    return pd.DataFrame(out, index=pd.Index(sc.index), columns=levels)


# ------------------------------------------------------------------- MuSiC2
def music2_base(sc, bulk, cell_type_labels, expr_low=20, markers=None):
    """sc: genes x cells; bulk: genes x samples; cell_type_labels: Series
    indexed by cell names -> subtype. Returns D as genes x types."""
    labels = pd.Index(cell_type_labels.loc[sc.columns])
    codes, uniq = pd.factorize(np.asarray(labels, dtype=object))
    k = len(uniq)

    # gene_all = intersect(rownames(bulk), rownames(sc)) -> bulk order
    gene_all_mask = bulk.index.isin(set(sc.index))
    gene_all = pd.Index(bulk.index)[gene_all_mask]
    bulk_arr = bulk.to_numpy()[gene_all_mask]
    bulk_gene_mask = bulk_arr.mean(axis=1) != 0  # rowMeans != 0
    sc_markers = gene_all[bulk_gene_mask] if markers is None else \
        pd.Index(gene_all[bulk_gene_mask]).intersection(pd.Index(markers))

    # ids in ORIGINAL sc row order (strictly increasing positions)
    sc_ix = pd.Index(sc.index)
    ids_mask = sc_ix.isin(set(sc_markers))
    ids = sc_ix[ids_mask]
    ids_idx = np.flatnonzero(ids_mask)

    X = sc.to_numpy(dtype=np.float64)
    order, counts, starts = _type_segments(codes, k)
    # per-type totals must run over ALL genes (y.sum() in the reference),
    # not just marker rows: derive them from the full column totals.
    totals = np.bincount(codes, weights=X.sum(axis=0), minlength=k)
    P = X[np.ix_(ids_idx, order)]  # single gather: marker rows + permutation
    sums = np.empty((len(ids_idx), k))
    for j in range(k):
        sums[:, j] = P[:, starts[j]:starts[j] + counts[j]].sum(axis=1)
    M_theta = sums / totals
    S = totals / counts
    S = np.where(S == 0, np.nan, S)
    M_S = np.nanmean(S)
    D = M_theta * M_S
    return pd.DataFrame(D, index=ids, columns=pd.Index(uniq))
