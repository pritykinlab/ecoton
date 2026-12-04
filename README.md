<p align="center">
  <img src="Ecoton_Logo.svg" width="250">
</p>

<h1 align="center">Ecoton</h1>

<p align="center">
  Expression colocalization of transcripts for niche discovery.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.9+-blue">
  <img src="https://img.shields.io/badge/status-active-success">
  <img src="https://img.shields.io/badge/license-MIT-green">
</p>

![Ecoton Diagram](Ecoton_schematic.png)

Ecoton takes as input the spatial coordinates and gene identities of individual transcripts and outputs a gene-gene colocalization graph along with spatial niches defined directly from transcript colocalization patterns.

The workflow is as follows:

1) Proximal transcripts from the same gene are clustered into metatranscripts.
2) A metatranscript–metatranscript spatial proximity graph is constructed based on local distances.
3) Gene pairs that colocalize more frequently than expected under a permutation-based null model are identified, yielding a gene–gene colocalization graph.
4) Archetypal decomposition of this graph produces soft gene modules.
5) Each archetype is mapped back to binned transcript expression in space using a linear combination of spatially normalized gene maps, giving archetype-specific niche intensity maps.
6) These continuous niche intensity maps are thresholdable at progressive levels to derive binary niches.
7) For downstream analyses, these transcript-level niches can optionally be intersected with cell segmentation to derive cell-level niche labels.

To install, run `pip install .` in this repository after cloning it.

## Quick Start Tutorial

Refer to `scripts/ecoton_quick_start_tutorial_lymph.ipynb` for a tutorial on using Ecoton for a public Xenium 5K human lymph node dataset. 

## CLI workflow

Ecoton can also be run directly from a command-line workflow. The following combines all steps of Ecoton before downstream analyses.

### Run as installed command

```bash
ecoton \
	--transcripts-path ../spatial_5k/data/transcripts.parquet \
	--transcripts-format parquet \
	--output-dir processed_data
```

(can also run as module instead, using `python -m ecoton`)

### Parameters

- `--mode` (default: `xenium_5k`)
- `--k` (default: `25`)
- `--seed` (default: `1`)
- `--organism` (default: `Human`)
- `--min-points` (default: `3`)
- `--bin-size` (default: `8.0`)
- `--smoothing-radius` (default: `8.0`)
- `--weight-threshold` (default: `0.3`)
- `--normalize-by-library-size` divides each bin's gene counts by its transcript count before smoothing and z-scoring (disabled by default). For normalized maps, the CLI uses all quality-filtered, predesigned-gene transcripts for both the gene maps and the denominator. Without this flag it uses only transcripts marked `metatranscript_gene`.
- `--library-size-genes GENE [GENE ...]` or `--library-size-genes genes.csv`/`genes.pkl` restricts the transcript count used as the library-size denominator to those gene labels; requires `--normalize-by-library-size`. CSV files can have one gene per row without a header, or a `gene`, `genes`, `gene_name`, or `gene_symbol` column (other columns are ignored). Pickle files (`.pkl` or `.pickle`) must contain a collection of gene labels; only load trusted pickle files. It does not filter the genes used to construct niche maps. Without this option, all transcripts contribute to the denominator.
- `--niche-normalization-pkl` loads previously saved niche-map normalization statistics; `--save-niche-normalization-pkl` saves the statistics used in this run. When loading statistics, provide the same library-size normalization flag and gene set used to create them.
- `--save-module-plot` to save selected module visualization

### Outputs

The workflow writes these files into `--output-dir`:

- `workflow.pkl`
- `runtime_tracking.pkl`
- `selected_archetypal_modules.png` (when `--save-module-plot` is set)

`results["transcripts"]` contains one transcript table with its original metadata
and a boolean `metatranscript_gene` column. Xenium modes retain only predesigned
transcripts with QV >= 20; MERFISH and CosMx use their existing predesigned-gene
filters, while `cosmx_prefiltered` uses the input as provided. The flag marks
the genes that pass the existing metatranscript gene-count filters.

This replaces `filtered_transcripts` and `normalization_transcripts`. To obtain
the old filtered table, use
`results["transcripts"].loc[results["transcripts"]["metatranscript_gene"]]`.
For library-size normalization, use all rows. Keeping all original columns for
the additional rows can require more memory than the former compact table.
The CLI records which rows were used for niche maps in
`workflow["niche_map_uses_all_transcripts"]`; the statistics scripts use this
to select the matching spatial grid.
