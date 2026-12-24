# Genomics of global sorghum populations reveals the functional landscape of environmental adaptation

This repository contains the source code and research notebooks for the paper **“Genomics of global sorghum populations reveals the functional landscape of environmental adaptation”**.

[中文说明](README.zh-CN.md)

## Publication

- Preprint: [bioRxiv](https://www.biorxiv.org/content/10.64898/2026.05.17.725773v1.full).
- Published article: **[Journal, citation and DOI/link to be added]**.

## Data availability

**Zenodo · [10.5281/zenodo.25583042](https://doi.org/10.5281/zenodo.25583042)**

[`config/data_files.yaml`](config/data_files.yaml) lists the source inputs and selected analysis results. All data paths are relative to the project’s `data/` directory. Preserve the subdirectories under `source/` and `results/` when downloading the files.

## Figure data and corresponding notebooks

Click a notebook number to open the English notebook. Maps use the Natural Earth country boundaries under `source/natural_earth/`.

### Main figures

| Figure | Description | Notebook | Notebook figure | Underlying data |
|---|---|---|---|---|
| Fig. 1A | Hypotheses for local adaptation | — | — | Conceptual diagram, no numerical data |
| Fig. 1B | Landrace collection sites, environments and neighbor-joining tree | [02](notebooks/02_environmental_gwas.ipynb) | Fig. 7 | `source/landraces_metadata.csv`<br>`results/landraces.snp_pruned.maf0.01.win15kb.step50.r20.5.ibs.nj.tree` |
| Fig. 1C | Redundancy analysis (RDA) | [02](notebooks/02_environmental_gwas.ipynb) | Fig. 8 | `results/RDA/landraces.snp_pruned.maf0.01.win15kb.step50.r20.5/rda_samples.csv`<br>`results/RDA/landraces.snp_pruned.maf0.01.win15kb.step50.r20.5/rda_env_contrib.csv`<br>`results/RDA/landraces.snp_pruned.maf0.01.win15kb.step50.r20.5/rda_explained.csv` |
| Fig. 1D | Environmental correlation network | [02](notebooks/02_environmental_gwas.ipynb) | Fig. 9 | `results/env_correlation_matrix.csv` |
| Fig. 2A–G | Genomic features, GEA landscape and flowering-time genes | [02](notebooks/02_environmental_gwas.ipynb) | Fig. 14 | `results/genomic_gea_landscape.main.csv.gz`<br>`results/genomic_gea_landscape.cloned_genes.csv.gz`<br>`results/genomic_gea_landscape.cloned_bins.csv.gz` |
| Fig. 2H | Local GEA and cis-eQTL signals at *LWD1* | [02](notebooks/02_environmental_gwas.ipynb) | Fig. 19 | `results/flowering_time_genes/Sobic.004G161701.v5.1.gsl.compact.csv.gz` |
| Fig. 2I | Local GEA and cis-eQTL signals at *ELF3* | [02](notebooks/02_environmental_gwas.ipynb) | Fig. 18 | `results/flowering_time_genes/Sobic.009G257300.v5.1.gsl.compact.csv.gz` |
| Fig. 3A–I | GEA enrichment across functional categories | [03](notebooks/03_functional_enrichment.ipynb) | Fig. 14 | `results/enrichment/local_adaptation/genomic_gene_features.main.csv.gz` |
| Fig. 4A | Spatial profiles around GSL-associated genes | [04](notebooks/04_spatial_distribution_around_genes.ipynb) | Fig. 6 | `results/spatial_distribution/gsl.gene_profiles.csv.gz` |
| Fig. 4B | Environmental variance explained by genomic context | [05](notebooks/05_variance_partitioning.ipynb) | Fig. 1 | `results/partition/variance_explained.plot_data.csv.gz` |
| Fig. 5 | Prediction of grain yield response to drought | [05](notebooks/05_variance_partitioning.ipynb) | Fig. 2 | `results/partition/prediction_performance.plot_data.csv.gz`<br>`results/partition/prediction_performance.samples.csv.gz` |

### Supplementary figures (S1–S25)

| Figure | Description | Notebook | Notebook figure | Underlying data |
|---|---|---|---|---|
| S1A | Geographic origins and botanical types | [02](notebooks/02_environmental_gwas.ipynb) | Fig. 1 | `source/landraces_metadata.csv` |
| S1B | Neighbor-joining tree by geographic region | [02](notebooks/02_environmental_gwas.ipynb) | Fig. 2 | `source/landraces_metadata.csv`<br>`results/landraces.snp_pruned.maf0.01.win15kb.step50.r20.5.ibs.nj.tree` |
| S2A | LD decay within 20 kb | [02](notebooks/02_environmental_gwas.ipynb) | Fig. 3 | `results/landraces_qc_maf0.05_het0.05.vcf.gz.ld_decay.csv.gz`<br>`results/landraces_qc_maf0.05_het0.05.vcf.gz.ld_decay.threshold_distances.csv.gz` |
| S2B | LD decay up to 50 Mb | [02](notebooks/02_environmental_gwas.ipynb) | Fig. 4 | `results/landraces_qc_maf0.05_het0.05.vcf.gz.multiscale_ld_decay.csv.gz` |
| S3 | Population genomic features in 1 Mb windows | [02](notebooks/02_environmental_gwas.ipynb) | Fig. 6 | `results/landraces_genome_tracks_1000000bp.csv.gz` |
| S4 | GWAS for growing season length (GSL) | [02](notebooks/02_environmental_gwas.ipynb) | Fig. 11 | `results/gwas/gsl/gsl.gemma/gsl.gemma.gwas_df_gwas_summary.csv.gz` |
| S5 | GWAS for precipitation of the warmest quarter (PHQ) | [02](notebooks/02_environmental_gwas.ipynb) | Fig. 10 | `results/gwas/bio18/bio18.gemma/bio18.gemma.gwas_df_gwas_summary.csv.gz` |
| S6 | GWAS for soil extractable aluminium (AL) | [02](notebooks/02_environmental_gwas.ipynb) | Fig. 12 | `results/gwas/al/al.gemma/al.gemma.gwas_df_gwas_summary.csv.gz` |
| S7 | GWAS for *Striga* habitat suitability (STR) | [02](notebooks/02_environmental_gwas.ipynb) | Fig. 13 | `results/gwas/striga/striga.gemma/striga.gemma.gwas_df_gwas_summary.csv.gz` |
| S8A | Enrichment of flowering-time genes | [02](notebooks/02_environmental_gwas.ipynb) | Fig. 16 | `results/enrichment/flowering_time_genes/flowering_time_genes.csv.gz`<br>`results/enrichment/flowering_time_genes/flowering_time_genes.histogram.csv.gz` |
| S8B | Non-CDS versus CDS variants in the full flowering-time gene set | [02](notebooks/02_environmental_gwas.ipynb) | Fig. 22 | `results/enrichment/flowering_time_genes/non_coding_vs_coding/flowering_non_coding_vs_coding.enrichment_and_ld_score_bg_to_fg.enrichment.csv.gz`<br>`results/enrichment/flowering_time_genes/non_coding_vs_coding/flowering_non_coding_vs_coding.enrichment_and_ld_score_bg_to_fg.ld_score.csv.gz` |
| S9A–E | Genomic compartments | [03](notebooks/03_functional_enrichment.ipynb) | Fig. 1 | `results/enrichment/local_adaptation/genomic_compartments.enrichment_and_ld_score_bg_to_fg.enrichment.csv.gz`<br>`results/enrichment/local_adaptation/genomic_compartments.enrichment_and_ld_score_bg_to_fg.ld_score.csv.gz` |
| S10A–F | Gene structures against a genic background | [03](notebooks/03_functional_enrichment.ipynb) | Fig. 2 | `results/enrichment/local_adaptation/gene_structure.genic.enrichment_and_ld_score_bg_to_fg.enrichment.csv.gz`<br>`results/enrichment/local_adaptation/gene_structure.genic.enrichment_and_ld_score_bg_to_fg.ld_score.csv.gz` |
| S11A–F | Gene structures against a genome-wide background | [03](notebooks/03_functional_enrichment.ipynb) | Fig. 3 | `results/enrichment/local_adaptation/gene_structure.genome.enrichment_and_ld_score_bg_to_fg.enrichment.csv.gz`<br>`results/enrichment/local_adaptation/gene_structure.genome.enrichment_and_ld_score_bg_to_fg.ld_score.csv.gz` |
| S12A–C | Coding consequences | [03](notebooks/03_functional_enrichment.ipynb) | Fig. 4 | `results/enrichment/local_adaptation/coding_mutations.consequences.enrichment_and_ld_score_bg_to_fg.enrichment.csv.gz`<br>`results/enrichment/local_adaptation/coding_mutations.consequences.enrichment_and_ld_score_bg_to_fg.ld_score.csv.gz` |
| S13 | Rare putative loss-of-function variants | [03](notebooks/03_functional_enrichment.ipynb) | Fig. 5 | `results/enrichment/local_adaptation/coding_mutations.lof_frequency.enrichment_and_ld_score_bg_to_fg.enrichment.csv.gz`<br>`results/enrichment/local_adaptation/coding_mutations.lof_frequency.enrichment_and_ld_score_bg_to_fg.ld_score.csv.gz` |
| S14A–C | Accessible chromatin regions (ACRs) | [03](notebooks/03_functional_enrichment.ipynb) | Fig. 6 | `results/enrichment/local_adaptation/epigenomic_features.acrs.enrichment_and_ld_score_bg_to_fg.enrichment.csv.gz`<br>`results/enrichment/local_adaptation/epigenomic_features.acrs.enrichment_and_ld_score_bg_to_fg.ld_score.csv.gz` |
| S15A–C | Unmethylated regions (UMRs) | [03](notebooks/03_functional_enrichment.ipynb) | Fig. 7 | `results/enrichment/local_adaptation/epigenomic_features.umrs.enrichment_and_ld_score_bg_to_fg.enrichment.csv.gz`<br>`results/enrichment/local_adaptation/epigenomic_features.umrs.enrichment_and_ld_score_bg_to_fg.ld_score.csv.gz` |
| S16 | Predicted riboSNitches | [03](notebooks/03_functional_enrichment.ipynb) | Fig. 8 | `results/enrichment/local_adaptation/ribosnitches.enrichment_and_ld_score_bg_to_fg.enrichment.csv.gz`<br>`results/enrichment/local_adaptation/ribosnitches.enrichment_and_ld_score_bg_to_fg.ld_score.csv.gz` |
| S17A–D | Phylogenetic conservation | [03](notebooks/03_functional_enrichment.ipynb) | Fig. 9 | `results/enrichment/local_adaptation/phylogenetic_conservation.enrichment_and_ld_score_bg_to_fg.enrichment.csv.gz`<br>`results/enrichment/local_adaptation/phylogenetic_conservation.enrichment_and_ld_score_bg_to_fg.ld_score.csv.gz` |
| S18 | Minor allele frequency (MAF) | [03](notebooks/03_functional_enrichment.ipynb) | Fig. 10 | `results/enrichment/local_adaptation/minor_allele_frequency.enrichment.csv.gz` |
| S19A–C | Nucleotide diversity (π) | [03](notebooks/03_functional_enrichment.ipynb) | Fig. 11 | `results/enrichment/local_adaptation/nucleotide_diversity.enrichment_and_ld_score_bg_to_fg.enrichment.csv.gz`<br>`results/enrichment/local_adaptation/nucleotide_diversity.enrichment_and_ld_score_bg_to_fg.ld_score.csv.gz` |
| S20A–D | Components of gene-proximal regions | [03](notebooks/03_functional_enrichment.ipynb) | Fig. 12 | `results/enrichment/local_adaptation/proximal_components.enrichment_and_ld_score_bg_to_fg.enrichment.csv.gz`<br>`results/enrichment/local_adaptation/proximal_components.enrichment_and_ld_score_bg_to_fg.ld_score.csv.gz` |
| S21A–D | Gene properties | [03](notebooks/03_functional_enrichment.ipynb) | Fig. 13 | `results/enrichment/local_adaptation/gene_level_features.enrichment.csv.gz` |
| S22A–B | Annotation enrichment in low-diversity regions and rare variants | [03](notebooks/03_functional_enrichment.ipynb) | Fig. 15 | `results/enrichment/low_diversity_and_rare_variants.csv.gz` |
| S23 | Spatial profiles around PHQ-associated genes | [04](notebooks/04_spatial_distribution_around_genes.ipynb) | Fig. 5 | `results/spatial_distribution/bio18.gene_profiles.csv.gz` |
| S24 | Spatial profiles around AL-associated genes | [04](notebooks/04_spatial_distribution_around_genes.ipynb) | Fig. 7 | `results/spatial_distribution/al.gene_profiles.csv.gz` |
| S25 | Spatial profiles around STR-associated genes | [04](notebooks/04_spatial_distribution_around_genes.ipynb) | Fig. 8 | `results/spatial_distribution/striga.gene_profiles.csv.gz` |

## Reproducing the analyses

[`environment.yml`](environment.yml) specifies the software environment and package versions used for the analyses. Create and activate the environment:

```bash
conda env create -f environment.yml
conda activate laenrich
```

Make the commands listed under “Additional executables required on PATH” in `environment.yml` available on `PATH` before starting Jupyter. Install LDSC 1.0.1 in a separate Python 2.7 environment. In notebooks 02 and 03, set `ldsc_bin` to the directory containing that environment’s `python` and `ldsc.py`, and set `plink` and `bcftools` to the corresponding executable paths.

Start the Jupyter kernel with the project root as its working directory.

Copy `config/project.example.yaml` to `config/project.yaml`, set `remote.project_root` to the project directory visible to the notebook kernel, adjust the CPU and memory settings under `resources.interactive` and `resources.environmental_gwas` to match your allocation, and run either the English notebooks in `notebooks/` or the Chinese notebooks in `notebooks.zh-CN/` in numerical order using the environment above. Both versions contain the same analysis code.

## License

The analysis code and Jupyter notebooks are released under the [MIT License](LICENSE). Data generated in this study are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Third-party data remain subject to their original licenses and terms of use.
