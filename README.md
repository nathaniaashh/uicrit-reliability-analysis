# UICrit Reliability Analysis

This repository contains the analysis scripts, derived tables, figures, and supporting materials for a study on inter-rater reliability and critique topics in the UICrit dataset.

## Data Source

The analysis uses the publicly available `uicrit_public.csv` dataset from the [Google Research UICrit repository](https://github.com/google-research-datasets/uicrit), distributed under the CC BY 4.0 license.

The dataset version used in this study corresponds to commit:

`adc92136cdaecf6a5c8bb85af08594dd9271eb00`

Downloaded on 20 October 2026.

## Repository Contents

The repository includes the following analysis materials:

- **Analysis scripts (`.py`):** Python scripts for data auditing, reliability analysis, topic modeling, regression analysis, sensitivity analysis, stratified analysis, multiple-comparison adjustment, and data reconciliation.
- **Intermediate data files (`.pkl`):** Serialized data objects generated and used during the analysis process.
- **Input and processed data (`.csv`):** Data files used in the analysis.
- **Derived tables (`.csv`):** Statistical results, model coefficients, reliability estimates, topic analysis outputs, and supporting analytical results.
- **Figures (`.png`):** Visualizations generated from the analysis.
- **Supporting logs (`.txt`):** Records of analytical procedures and selected outputs.
- **Dependencies (`requirements.txt`):** Python package requirements for the analysis environment.
- **Environment information (`versi.py`):** A script to display the Python version and installed package versions.

## Analysis Updates

This repository was updated following a re-analysis of the UICrit dataset during the manuscript revision process.

The updates include:

- Additional analysis scripts and supporting files for the revised analytical procedures.
- New intermediate data files, derived tables, and supporting logs.
- Updated versions of existing analysis scripts and statistical output tables to reflect the revised results.
- Retention of previously unchanged analysis materials.

The updated repository provides the analysis code and supporting materials corresponding to the analyses reported in the revised manuscript.

## Reproducibility

The analysis scripts and supporting materials are provided to facilitate inspection and reproducibility of the reported analyses.

The required Python packages are listed in `requirements.txt`. The `versi.py` script can be used to inspect the Python and package versions available in the execution environment.

The intermediate data files and derived outputs are included to support the analytical procedures and facilitate examination of the results.

## Version History

Repository updates are tracked through Git commits. Each commit records additions and modifications to the analysis materials.

The version corresponding to the revised manuscript is available at:

**Commit:** 9d7282071c98184f021c074dbd168a3abe54b519

**Commit URL:** https://github.com/nathaniaashh/uicrit-reliability-analysis/commit/9d7282071c98184f021c074dbd168a3abe54b519 
