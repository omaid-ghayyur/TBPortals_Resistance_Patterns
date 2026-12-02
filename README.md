# TB Portals Analysis Code

This repository contains the Python code used for the tuberculosis data analysis reported in the PLOS ONE manuscript.

## Files

- `tb2.py`, `tb3.py`, `tb4.py`: exploratory data preparation, feature analysis and statistical analysis scripts.
- `tbp_data.py`: loads the TB Portals data, prepares resistance labels and builds analysis features.
- `tbp_models.py`: model pipelines, nested cross-validation and performance metrics.
- `tbp_style.py`: shared settings for figures and figure export.

## Data

The analysis modules expect the five TB Portals CSV files below in one data directory:

- `TB_Portals_Patient_Cases_August_2023.csv`
- `TB_Portals_DST_August_2023.csv`
- `TB_Portals_Regimens_August_2023.csv`
- `TB_Portals_Specimen_August_2023.csv`
- `TB_Portals_Biochemistry_August_2023.csv`

The dataset is not included in this repository. Obtain it from the TB Portals resource and ensure that its use and redistribution comply with the applicable data-access terms.

## Requirements

The code uses Python and the following main packages:

`numpy`, `pandas`, `scikit-learn`, `scipy`, `imbalanced-learn`, `matplotlib`, `seaborn`, `lightgbm`, `xgboost`, and `Pillow`.

The exploratory scripts (`tb2.py`, `tb3.py`, and `tb4.py`) also use TensorFlow and Google Colab.

Install the packages required for the scripts you intend to run. Package versions should be recorded for reproducibility.

## Running the analysis

1. Place the five CSV files in a local data directory.
2. Run the relevant analysis script or import the reusable modules from `src`.
3. For the modular analysis, load the data with `analysis_frame(data_dir)` from `tbp_data.py`, then use the functions in `tbp_models.py` for model evaluation.
4. Set file paths and analysis options to match your environment before running the exploratory scripts. These scripts contain Google Colab paths and may need adjustment for local use.

The code does not include the input dataset or the manuscript's result files.
