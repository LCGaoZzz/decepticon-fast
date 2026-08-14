# decepticon-fast

Fast Python/Rust reimplementation of the three DECEPTICONx **signature
matrix builders** — `BayesPrism_base`, `Monocle3_base`, `MuSiC2_base` — with
outputs that are **bit-for-bit identical** to the original R semantics.

* **~341x faster** than a faithful line-by-line port of the R sources
  (36 ms vs 12.3 s for the full three-method pipeline on 18k genes x 4k
  cells x 8 cell types, in-process paired measurement) — see
  [Benchmark](#performance).
* **Bit-exact** outputs (`max_abs_err == 0.0`) against the packaged
  pure-Python semantic oracle, itself validated against the 18 signature
  matrices shipped in the DECEPTICONx repository via structural anchors.
* Pure-Python fallback with identical outputs when the compiled extension
  is unavailable.
* Ships with a realistic **test-data generator using real gene symbols**
  (sampled from the bundled gencode.v22 table) and real DECEPTICONx subtype
  names.

The heavy lifting is a pyo3 + rayon native extension (default backend,
`get_backend() == "rust"`); a pure numpy/pandas implementation of the exact
same semantics (`"python"` backend) is bundled as the fallback and doubles
as the correctness oracle. Both are validated to produce identical bits on
generated campaign-style data (18k genes x 4k cells x 8 types and smaller),
and the oracle's semantics were validated during the optimization campaign
against the 18 signature matrices shipped in the DECEPTICONx repository via
structural anchors (see *Precision* below).

[中文说明](#中文快速上手) | [Installation](#installation) | [Quick start](#quick-start) | [API](#api) | [Benchmark](#performance) | [Precision](#precision)

## Installation

**From GitHub (any platform with a Rust toolchain):**

```bash
pip install git+https://github.com/LCGaoZzz/decepticon-fast
```

Building from source requires Python >= 3.11 plus the
[Rust toolchain](https://rustup.rs/) (cargo). numpy and pandas are pulled
in automatically.

**Prebuilt wheel (Windows, CPython 3.11):** grab
`decepticon_fast-0.1.0-cp311-cp311-win_amd64.whl` from the
[latest release](https://github.com/LCGaoZzz/decepticon-fast/releases/latest)
and install it directly — it bundles the compiled Rust extension
and the annotation tables, so no external data setup is needed:

```bash
pip install decepticon_fast-0.1.0-cp311-cp311-win_amd64.whl
```

**From a source checkout (development):**

```bash
git clone https://github.com/LCGaoZzz/decepticon-fast
cd decepticon-fast
maturin build --release -i python
pip install --force-reinstall target/wheels/decepticon_fast-*.whl
```

If the native extension is unavailable (pure-Python platform, broken wheel),
`import decepticon_fast` transparently falls back to the pure-Python backend;
`decepticon_fast.get_backend()` reports which one is active (`"rust"` or
`"python"`). Outputs are identical either way.

## Quick start

```python
import decepticon_fast as dfst

sc, labels, bulk = dfst.make_test_data("M")   # realistic test data (see below)
meta = labels.to_frame("subtype")

bp = dfst.bayesprism_base(bulk, sc, labels)   # genes x types DataFrame
mo = dfst.monocle3_base(sc, meta)
mu = dfst.music2_base(sc, bulk, labels)
```

## API

All three builders take **genes x cells / genes x samples pandas DataFrames
of raw integer counts** and return `pandas.DataFrame` (genes x types), with
the same argument order as the R functions ported line by line.

### `bayesprism_base(bulk, sc, cell_type_labels, species="hs", input_type="count.matrix", gene_group=("Rb","Mrp","other_Rb","chrM","MALAT1","chrX","chrY"), gene_type="protein_coding", outlier_cut=0.01, outlier_fraction=0.1, pseudo_min=1e-8)`

Note the argument order `(bulk, sc)` — identical to the R `BayesPrism_base`.
Pipeline: `cleanup.genes` (uppercased symbol or split ENS id group
membership) -> keep genes with >= 1 positive cell -> `select.gene.type`
(raw symbol matched against the gencode.v22 table, first file-order match
wins) -> `filter.bulk.outlier` on the bulk side -> collapse per cell type ->
`norm.to.one` (with the `pseudo.min = 1e-8` floor and the all-nonzero-row
exception). Returns phi^T (genes x types), i.e. exactly what DECEPTICONx
writes to disk.

### `monocle3_base(sc, cell_metadata)`

`cell_metadata`: DataFrame indexed by cell names, first column = subtype.
Size factors use monocle3's `"mean-geometric-mean-total"` estimator; the
normalized matrix is `X / sf` and each type column is the per-gene mean over
its cells. Columns are **sorted** subtype labels (R `as.factor` level
order), unlike the other two methods.

### `music2_base(sc, bulk, cell_type_labels, expr_low=20, markers=None)`

`gene_all = intersect(rownames(bulk), rownames(sc))` in bulk order; markers
are the genes with nonzero bulk row-means (optionally intersected with
`markers`), gathered in **original sc row order**; `M.S` is a **scalar**
(nanmean of per-type mean library sizes); `D = M_theta * M.S`. See *Known
semantic finding* below.

### Utilities

- `clear_caches()` — drop all process-level input-derived caches (both
  backends). Safe to call any time; results never depend on cache state
  under the input contract below.
- `get_backend()` — `"rust"` or `"python"`.
- `make_test_data(preset="S"|"M"|"L", seed=None, path=None)` — generate a
  realistic `(sc, labels, bulk)` triple: gene symbols sampled from the
  packaged gencode.v22 table (75% protein-coding), subtype names from the
  shipped DECEPTICONx B-cell signature matrix, negative-binomial counts with
  per-type markers and per-cell library sizes, pseudo-bulk mixtures plus
  outlier genes. Presets: S = 5k genes x 1k cells x 5 types x 8 bulk,
  M = 18k x 4k x 8 x 30, L = 22k x 10k x 10 x 50. With `path=...` the data
  is also saved as `.npz` (campaign layout) for reuse by
  `benchmarks/bench.py`.

## Performance

Reference numbers from the optimization campaign machine (mixed Rust/Python
release build, warm caches, in-process paired measurement; M preset =
18k genes x 4k cells x 8 types, bulk 30 — all three methods run once):

| implementation                              | M pipeline | vs faithful port |
|---------------------------------------------|-----------:|-----------------:|
| faithful pure-Python port of the R sources  |   ~12.3 s  |            1x    |
| **decepticon-fast, rust backend**           | ~36-50 ms  |        ~341x     |
| **decepticon-fast, python fallback**        |   ~1.2 s   |         ~10x     |
| rust backend, L preset (22k x 10k x 10)     |   0.129 s  |                  |

How the rust backend got there (optimization-campaign trajectory on the M
preset; each step is a measured, bit-exact checkpoint):

| round | change                                                     | speedup |
|------:|-------------------------------------------------------------|--------:|
|     0 | faithful pure-Python port (baseline / oracle)               |     1x  |
|     1 | eliminate per-type matrix copies, BLAS one-hot collapse     |    41x  |
|     2 | fuse monocle3's size-factor division into the collapse      |    51x  |
|     3 | full-stack Rust (pyo3 + rayon), annotation/filter in Rust   |   170x  |
|     4 | cache all input-derived work (totals, gene classes, labels) |   262x  |
|     5 | exact f32 resident storage (guarded, integer counts < 2^24) | **341x**|

Verification run at packaging time (same box, busier machine state — the
rust pipeline and the fallback both scaled up by the same ~1.3-1.5x factor,
which is exactly the documented run-to-run variance): fallback 1.86 s,
rust backend 61.1 ms, speedup 30x, max_err 0.0, f32 path taken on all
calls; the unmodified campaign module re-measured in the same state gave
64.3 ms, i.e. the packaged wrapper adds nothing over the champion.

Run it yourself:

```bash
python benchmarks/bench.py --preset M
```

which prints per-method oracle vs package times, speedups, the pipeline
total, and (rust backend) the f32-path usage counters.

### Measurement notes (please read before timing)

- The rust backend memoises derived quantities keyed on the *identity* of
  the input objects (see cache contract). Benchmark numbers are
  **steady-state** numbers: the first call on a fresh matrix pays a one-off
  cold scan (annotation parse + f32 conversion, a single extra matrix pass).
- On hybrid (P-core/E-core) CPUs, **process-isolated** timings of the rust
  path show roughly **+-40% run-to-run noise** depending on which cores the
  OS assigns, which can swamp 10x-scale differences. For comparisons,
  measure both sides **in the same process, interleaved** (that is what
  `benchmarks/bench.py` does), or pin cores/affinity explicitly.

## Precision

- Outputs are **bit-exact** against the line-by-line semantic oracle (the
  packaged pure-Python port). This is by construction, not tolerance: all
  collapsed sums are integer-valued counts (< 2^53) so summation order is
  irrelevant; divisions are true IEEE divides performed before
  accumulation; and `monocle3_base` reproduces numpy's pairwise summation
  for the log-mean of the size factors (ported into Rust) and the same
  divide-then-sum structure per type.
- The **oracle's semantics** (i.e. the R behaviour) were validated against
  the 18 signature matrices shipped in the DECEPTICONx repository through
  structural anchors: BayesPrism columns sum to 1 with the `1e-8`
  `pseudo.min` floor; monocle3 columns sum to the geometric-mean library
  size `exp(mean(log T_j))` — an identity of the size-factor construction;
  MuSiC2 columns sum to `M.S * marker_fraction` per type.
- The rust f32 fast path stores the resident sc matrix as **f32** — only
  after a guard proves every element is an integer with `|v| < 2^24`
  (exactly representable in f32), so widening back to f64 is elementwise
  exact and every downstream operation sees identical operands. A matrix
  that fails the guard (NaN/inf/non-integer/large values, exotic strides)
  runs the **f64 code path automatically** with identical results
  (`f32_usage()` reports the split).

## Cache contract

Both backends assume **inputs are immutable** between calls: the sc/bulk
DataFrames and label Series are treated as read-only, and derived values
(column totals, gene classifications, label alignment, the f32 copy) are
cached process-wide keyed on object identity/buffer pointer (strong
references pin the keys; caches are capacity-capped at 64 entries —
overflow clears the whole cache; `set_data_dir()` changes clear the
annotation cache). If you mutate an input in place and call again, call
`clear_caches()` first. Reassigning variables to new objects is always safe
(old entries just age out of the cap).

## Known semantic finding: shipped MuSiC2 matrices vs the MuSiC2_base wrapper

The signature matrix files shipped in the DECEPTICONx repository for
MuSiC2 do **not** match the repository's own `MuSiC2_base` wrapper
semantics: the shipped files have per-type column sums that *vary with the
type* (consistent with the full MuSiC `music_basis` per-type cell sizes),
while the wrapper applies a single scalar `M.S` to every type. This package
implements the **wrapper** (i.e. the R source code of `MuSiC2_base`), which
is what a re-run of the pipeline reproduces.

## Monocle3 dead code

The R `Monocle3_base` calls `preprocess_cds` / `reduce_dimension` /
`cluster_cells` (PCA/UMAP/Louvain) before aggregating; none of those steps
influence the written signature matrix (the aggregation uses only the raw
counts, the size factors, and the provided cell labels). This package does
not execute them, so it avoids the entire dimensionality-reduction cost
with zero output impact.

## Development

```bash
maturin build --release -i python && pip install --force-reinstall target/wheels/decepticon_fast-*.whl
python -m pytest tests/ -v
python benchmarks/bench.py --preset M
```

## 中文快速上手

`decepticon-fast` 是 DECEPTICONx 三个 signature matrix 构建方法
(`BayesPrism_base` / `Monocle3_base` / `MuSiC2_base`)的 Python + Rust
高速重实现,替代原 R 包调用。输出与 R 语义**逐位一致**(bit-exact),
管线耗时约为忠实 Python 移植的 1/341(18k 基因 x 4k 细胞 x 8 细胞类型
基准,约 36-50 ms)。

**安装**(需 Python >= 3.11;源码编译需 [Rust 工具链](https://rustup.rs/)):

```bash
pip install git+https://github.com/LCGaoZzz/decepticon-fast
```

**用法**:

```python
import decepticon_fast as dfst

# 方式一:用内置生成器造真实基因 ID 的测试数据
sc, labels, bulk = dfst.make_test_data("M")     # S/M/L 三档规模
bp = dfst.bayesprism_base(bulk, sc, labels)     # genes x types DataFrame
mo = dfst.monocle3_base(sc, labels.to_frame("subtype"))
mu = dfst.music2_base(sc, bulk, labels)

# 方式二:接你自己的数据(genes x cells / genes x samples 的原始整数计数)
# bp = dfst.bayesprism_base(bulk_df, sc_df, labels_series)
```

**要点**:

* `dfst.get_backend()` 返回 `"rust"`(默认)或 `"python"`(自动回退),
  两种后端输出完全一致;`dfst.clear_caches()` 清空进程内缓存。
* 输入在两次调用之间应当保持不可变;原地修改后请先 `clear_caches()`。
* 精度与性能的完整说明、已知语义发现(仓库自带 MuSiC2 文件与其包装器
  语义不一致、Monocle3 的 PCA/UMAP 是死代码)见上文英文章节。

`DECEPX_TIMING=1` makes the native extension print per-phase microsecond
breakdowns (annotation load, collapse kernel, f32 conversion, ...) to
stderr.

## Acknowledgments and licenses

- **DECEPTICONx** (Hao-Zou-lab) — the three signature-matrix builder
  pipelines this package reimplements.
- **BayesPrism** (Tinyi Chu, Charles G. Danko; Danko Lab,
  https://github.com/Danko-Lab/BayesPrism) — the two annotation tables
  bundled under `decepticon_fast/data/` (`genelist.hs.new.txt`,
  `gencode.v22.broad.category.txt`) originate from BayesPrism's
  `inst/extdata` and are redistributed here as part of this package solely
  to reproduce its gene-filtering semantics. The BayesPrism source snapshot
  used carries no standalone LICENSE file; its package DESCRIPTION declares
  **License: GPL-2 | GPL-3**, and those terms apply to the bundled data
  files (and to nothing else in this package). Package code is MIT.
- **monocle3** (Trapnell Lab) — the size-factor estimator and aggregation
  semantics ported by `monocle3_base`.
- **MuSiC / MuSiC2** (Xuran Wang, Hao Feng et al.) — the basis-matrix
  semantics ported by `music2_base`.
- **InstaPrism** — methodological precedent for a fast standalone
  reimplementation of the DECEPTICONx signature-matrix stage.
