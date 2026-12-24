# Genomics of global sorghum populations reveals the functional landscape of environmental adaptation

本项目包含论文 **“Genomics of global sorghum populations reveals the functional landscape of environmental adaptation”** 的源代码和科研笔记。

[English README](README.md)

## 发表信息

- 预印本：[bioRxiv](https://www.biorxiv.org/content/10.64898/2026.05.17.725773v1.full)。
- 正式发表版本：**[期刊、引用信息及 DOI/链接待补充]**。

## 数据获取

**Zenodo · [10.5281/zenodo.25583042](https://doi.org/10.5281/zenodo.25583042)**

[`config/data_files.yaml`](config/data_files.yaml) 列出原始输入文件和选定的分析结果。所有数据路径均相对于项目的 `data/` 目录。下载后请保留 `source/` 和 `results/` 下的子目录结构。

## 论文图件、笔记与绘图数据

点击笔记编号可打开对应的中文笔记。地图使用 `source/natural_earth/` 下的 Natural Earth 国界数据。

### 主图

| 论文图号 | 内容 | 笔记 | 笔记图号 | 绘图数据 |
|---|---|---|---|---|
| Fig. 1A | 局域适应的竞争假说 | — | — | 概念示意图，无绘图数据 |
| Fig. 1B | 地方品种采集地、环境变量及邻接树 | [02](notebooks.zh-CN/02_environmental_gwas.ipynb) | 图 7 | `source/landraces_metadata.csv`<br>`results/landraces.snp_pruned.maf0.01.win15kb.step50.r20.5.ibs.nj.tree` |
| Fig. 1C | 冗余分析（RDA） | [02](notebooks.zh-CN/02_environmental_gwas.ipynb) | 图 8 | `results/RDA/landraces.snp_pruned.maf0.01.win15kb.step50.r20.5/rda_samples.csv`<br>`results/RDA/landraces.snp_pruned.maf0.01.win15kb.step50.r20.5/rda_env_contrib.csv`<br>`results/RDA/landraces.snp_pruned.maf0.01.win15kb.step50.r20.5/rda_explained.csv` |
| Fig. 1D | 环境变量相关网络 | [02](notebooks.zh-CN/02_environmental_gwas.ipynb) | 图 9 | `results/env_correlation_matrix.csv` |
| Fig. 2A–G | 基因组特征、GEA 景观及开花时间基因 | [02](notebooks.zh-CN/02_environmental_gwas.ipynb) | 图 14 | `results/genomic_gea_landscape.main.csv.gz`<br>`results/genomic_gea_landscape.cloned_genes.csv.gz`<br>`results/genomic_gea_landscape.cloned_bins.csv.gz` |
| Fig. 2H | *LWD1* 的局部 GEA 和 cis-eQTL 信号 | [02](notebooks.zh-CN/02_environmental_gwas.ipynb) | 图 19 | `results/flowering_time_genes/Sobic.004G161701.v5.1.gsl.compact.csv.gz` |
| Fig. 2I | *ELF3* 的局部 GEA 和 cis-eQTL 信号 | [02](notebooks.zh-CN/02_environmental_gwas.ipynb) | 图 18 | `results/flowering_time_genes/Sobic.009G257300.v5.1.gsl.compact.csv.gz` |
| Fig. 3A–I | 不同功能类别中的 GEA 富集 | [03](notebooks.zh-CN/03_functional_enrichment.ipynb) | 图 14 | `results/enrichment/local_adaptation/genomic_gene_features.main.csv.gz` |
| Fig. 4A | 生长季长度（GSL）关联基因周围的空间分布 | [04](notebooks.zh-CN/04_spatial_distribution_around_genes.ipynb) | 图 6 | `results/spatial_distribution/gsl.gene_profiles.csv.gz` |
| Fig. 4B | 不同基因组类别解释的环境方差比例 | [05](notebooks.zh-CN/05_variance_partitioning.ipynb) | 图 1 | `results/partition/variance_explained.plot_data.csv.gz` |
| Fig. 5 | 干旱下籽粒产量响应的预测 | [05](notebooks.zh-CN/05_variance_partitioning.ipynb) | 图 2 | `results/partition/prediction_performance.plot_data.csv.gz`<br>`results/partition/prediction_performance.samples.csv.gz` |

### 补图（S1–S25）

| 论文图号 | 内容 | 笔记 | 笔记图号 | 绘图数据 |
|---|---|---|---|---|
| S1A | 地方品种的地理来源与植物学类型 | [02](notebooks.zh-CN/02_environmental_gwas.ipynb) | 图 1 | `source/landraces_metadata.csv` |
| S1B | 按地理区域标注的邻接树 | [02](notebooks.zh-CN/02_environmental_gwas.ipynb) | 图 2 | `source/landraces_metadata.csv`<br>`results/landraces.snp_pruned.maf0.01.win15kb.step50.r20.5.ibs.nj.tree` |
| S2A | 20 kb 内的 LD 衰减 | [02](notebooks.zh-CN/02_environmental_gwas.ipynb) | 图 3 | `results/landraces_qc_maf0.05_het0.05.vcf.gz.ld_decay.csv.gz`<br>`results/landraces_qc_maf0.05_het0.05.vcf.gz.ld_decay.threshold_distances.csv.gz` |
| S2B | 最远至 50 Mb 的 LD 衰减 | [02](notebooks.zh-CN/02_environmental_gwas.ipynb) | 图 4 | `results/landraces_qc_maf0.05_het0.05.vcf.gz.multiscale_ld_decay.csv.gz` |
| S3 | 1 Mb 窗口内的群体基因组特征 | [02](notebooks.zh-CN/02_environmental_gwas.ipynb) | 图 6 | `results/landraces_genome_tracks_1000000bp.csv.gz` |
| S4 | 生长季长度（GSL）的 GWAS | [02](notebooks.zh-CN/02_environmental_gwas.ipynb) | 图 11 | `results/gwas/gsl/gsl.gemma/gsl.gemma.gwas_df_gwas_summary.csv.gz` |
| S5 | 最暖季度降水量（PHQ）的 GWAS | [02](notebooks.zh-CN/02_environmental_gwas.ipynb) | 图 10 | `results/gwas/bio18/bio18.gemma/bio18.gemma.gwas_df_gwas_summary.csv.gz` |
| S6 | 土壤可提取铝（AL）的 GWAS | [02](notebooks.zh-CN/02_environmental_gwas.ipynb) | 图 12 | `results/gwas/al/al.gemma/al.gemma.gwas_df_gwas_summary.csv.gz` |
| S7 | 独脚金生境适宜性（STR）的 GWAS | [02](notebooks.zh-CN/02_environmental_gwas.ipynb) | 图 13 | `results/gwas/striga/striga.gemma/striga.gemma.gwas_df_gwas_summary.csv.gz` |
| S8A | 开花时间基因富集 | [02](notebooks.zh-CN/02_environmental_gwas.ipynb) | 图 16 | `results/enrichment/flowering_time_genes/flowering_time_genes.csv.gz`<br>`results/enrichment/flowering_time_genes/flowering_time_genes.histogram.csv.gz` |
| S8B | 完整开花时间基因集的非 CDS 与 CDS 变异比较 | [02](notebooks.zh-CN/02_environmental_gwas.ipynb) | 图 22 | `results/enrichment/flowering_time_genes/non_coding_vs_coding/flowering_non_coding_vs_coding.enrichment_and_ld_score_bg_to_fg.enrichment.csv.gz`<br>`results/enrichment/flowering_time_genes/non_coding_vs_coding/flowering_non_coding_vs_coding.enrichment_and_ld_score_bg_to_fg.ld_score.csv.gz` |
| S9A–E | 基因组区室 | [03](notebooks.zh-CN/03_functional_enrichment.ipynb) | 图 1 | `results/enrichment/local_adaptation/genomic_compartments.enrichment_and_ld_score_bg_to_fg.enrichment.csv.gz`<br>`results/enrichment/local_adaptation/genomic_compartments.enrichment_and_ld_score_bg_to_fg.ld_score.csv.gz` |
| S10A–F | 基因结构（基因区背景） | [03](notebooks.zh-CN/03_functional_enrichment.ipynb) | 图 2 | `results/enrichment/local_adaptation/gene_structure.genic.enrichment_and_ld_score_bg_to_fg.enrichment.csv.gz`<br>`results/enrichment/local_adaptation/gene_structure.genic.enrichment_and_ld_score_bg_to_fg.ld_score.csv.gz` |
| S11A–F | 基因结构（全基因组背景） | [03](notebooks.zh-CN/03_functional_enrichment.ipynb) | 图 3 | `results/enrichment/local_adaptation/gene_structure.genome.enrichment_and_ld_score_bg_to_fg.enrichment.csv.gz`<br>`results/enrichment/local_adaptation/gene_structure.genome.enrichment_and_ld_score_bg_to_fg.ld_score.csv.gz` |
| S12A–C | 编码变异的功能后果 | [03](notebooks.zh-CN/03_functional_enrichment.ipynb) | 图 4 | `results/enrichment/local_adaptation/coding_mutations.consequences.enrichment_and_ld_score_bg_to_fg.enrichment.csv.gz`<br>`results/enrichment/local_adaptation/coding_mutations.consequences.enrichment_and_ld_score_bg_to_fg.ld_score.csv.gz` |
| S13 | 低频候选功能缺失变异 | [03](notebooks.zh-CN/03_functional_enrichment.ipynb) | 图 5 | `results/enrichment/local_adaptation/coding_mutations.lof_frequency.enrichment_and_ld_score_bg_to_fg.enrichment.csv.gz`<br>`results/enrichment/local_adaptation/coding_mutations.lof_frequency.enrichment_and_ld_score_bg_to_fg.ld_score.csv.gz` |
| S14A–C | 开放染色质区域（ACR） | [03](notebooks.zh-CN/03_functional_enrichment.ipynb) | 图 6 | `results/enrichment/local_adaptation/epigenomic_features.acrs.enrichment_and_ld_score_bg_to_fg.enrichment.csv.gz`<br>`results/enrichment/local_adaptation/epigenomic_features.acrs.enrichment_and_ld_score_bg_to_fg.ld_score.csv.gz` |
| S15A–C | 未甲基化区域（UMR） | [03](notebooks.zh-CN/03_functional_enrichment.ipynb) | 图 7 | `results/enrichment/local_adaptation/epigenomic_features.umrs.enrichment_and_ld_score_bg_to_fg.enrichment.csv.gz`<br>`results/enrichment/local_adaptation/epigenomic_features.umrs.enrichment_and_ld_score_bg_to_fg.ld_score.csv.gz` |
| S16 | 预测的 riboSNitches | [03](notebooks.zh-CN/03_functional_enrichment.ipynb) | 图 8 | `results/enrichment/local_adaptation/ribosnitches.enrichment_and_ld_score_bg_to_fg.enrichment.csv.gz`<br>`results/enrichment/local_adaptation/ribosnitches.enrichment_and_ld_score_bg_to_fg.ld_score.csv.gz` |
| S17A–D | 系统发育保守性 | [03](notebooks.zh-CN/03_functional_enrichment.ipynb) | 图 9 | `results/enrichment/local_adaptation/phylogenetic_conservation.enrichment_and_ld_score_bg_to_fg.enrichment.csv.gz`<br>`results/enrichment/local_adaptation/phylogenetic_conservation.enrichment_and_ld_score_bg_to_fg.ld_score.csv.gz` |
| S18 | 次要等位基因频率（MAF） | [03](notebooks.zh-CN/03_functional_enrichment.ipynb) | 图 10 | `results/enrichment/local_adaptation/minor_allele_frequency.enrichment.csv.gz` |
| S19A–C | 核苷酸多样性（π） | [03](notebooks.zh-CN/03_functional_enrichment.ipynb) | 图 11 | `results/enrichment/local_adaptation/nucleotide_diversity.enrichment_and_ld_score_bg_to_fg.enrichment.csv.gz`<br>`results/enrichment/local_adaptation/nucleotide_diversity.enrichment_and_ld_score_bg_to_fg.ld_score.csv.gz` |
| S20A–D | 基因近端区域的组成成分 | [03](notebooks.zh-CN/03_functional_enrichment.ipynb) | 图 12 | `results/enrichment/local_adaptation/proximal_components.enrichment_and_ld_score_bg_to_fg.enrichment.csv.gz`<br>`results/enrichment/local_adaptation/proximal_components.enrichment_and_ld_score_bg_to_fg.ld_score.csv.gz` |
| S21A–D | 基因属性 | [03](notebooks.zh-CN/03_functional_enrichment.ipynb) | 图 13 | `results/enrichment/local_adaptation/gene_level_features.enrichment.csv.gz` |
| S22A–B | 低多样性区域和稀有变异中的注释富集 | [03](notebooks.zh-CN/03_functional_enrichment.ipynb) | 图 15 | `results/enrichment/low_diversity_and_rare_variants.csv.gz` |
| S23 | PHQ 关联基因周围的空间分布 | [04](notebooks.zh-CN/04_spatial_distribution_around_genes.ipynb) | 图 5 | `results/spatial_distribution/bio18.gene_profiles.csv.gz` |
| S24 | AL 关联基因周围的空间分布 | [04](notebooks.zh-CN/04_spatial_distribution_around_genes.ipynb) | 图 7 | `results/spatial_distribution/al.gene_profiles.csv.gz` |
| S25 | STR 关联基因周围的空间分布 | [04](notebooks.zh-CN/04_spatial_distribution_around_genes.ipynb) | 图 8 | `results/spatial_distribution/striga.gene_profiles.csv.gz` |

## 如何复现

[`environment.yml`](environment.yml) 记录分析使用的软件环境和包版本。创建并激活环境：

```bash
conda env create -f environment.yml
conda activate laenrich
```

启动 Jupyter 前，请确保 `environment.yml` 中“Additional executables required on PATH”下列出的命令可通过 `PATH` 调用。请在独立的 Python 2.7 环境中安装 LDSC 1.0.1。在笔记 02 和 03 中，将 `ldsc_bin` 设为该环境中 `python` 和 `ldsc.py` 所在的目录，并将 `plink` 和 `bcftools` 设为各自的可执行文件路径。

请将项目根目录设为 Jupyter 内核的工作目录。

将 `config/project.example.yaml` 复制为 `config/project.yaml`，把 `remote.project_root` 设置为 notebook kernel 可访问的项目目录，根据实际分配的资源填写 `resources.interactive` 和 `resources.environmental_gwas` 下的 CPU 核数与内存，再使用上述环境按编号顺序运行笔记。项目提供两套笔记：`notebooks/` 为英文版，`notebooks.zh-CN/` 为中文版，两套版本的分析代码相同，选择其中一套即可。

## 许可证

分析代码和 Jupyter 笔记本采用 [MIT 许可证](LICENSE)。本研究产生的数据采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 许可。第三方数据仍遵循其原始许可和使用条款。
