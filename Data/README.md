# Data folder

This folder holds the small input files for each dataset: calibration files, codebooks and FPKM tables, plus the benchmarking result tables in `benchmarking/`. These are tracked in the repository.

Raw images are too large for GitHub and are deposited on Zenodo (LM39 cell line and liver: [DOI to be added]; LM50GS mouse brain: [DOI to be added]). Download them into the matching dataset folder below. Decoding and colocalisation outputs are not deposited; they are created under `output/` when the pipeline is run.

`main_dir` defaults to the repository folder, and can be pointed elsewhere with the environment variable `GUIDESTAR_MAIN_DIR`.

```
Data/
├── LM39_cell/                                   # AML-12 cell line (LM39, 25 FOVs): raw .dax/.inf images
│   ├── calibration/
│   ├── codebook/                            # codebook_data.tsv, fpkm_data.tsv
│   └── output/
│       ├── user_25FOVs_mag0_10_lc400_<DATE_TIME>/   # decoding output of MainScript_MERFISH_cell.py
│       └── colocalisation/                  # colocalisation csv files
├── LM39_tissue/                                    # liver tissue (LM39, 49 FOVs): raw .dax/.inf images
│   ├── calibration/
│   ├── codebook/
│   └── output/
│       ├── user_49FOVs_mag0_10_lc400_<DATE_TIME>/   # decoding output of MainScript_MERFISH_tissue.py
│       └── colocalisation/                  # colocalisation csv files
├── 20250728_Lm50GS_mbrain_3cT3/             # mouse brain (LM50GS, 86 FOVs)
│   ├── S10/hybNN_1/                         # raw .ome.tif images, one folder per hybridisation round
│   ├── calibrationTriton/
│   ├── codebook/                            # codebook_data.tsv, fpkm_data.txt
│   ├── DAPI_1/, DAPI_single_frame/, Fused_DAPI.tif
│   ├── cellpose_training/                   # Cellpose masks
│   ├── Final_cellpose_assign_10px_dilation/ # spot-to-cell assignment and cell typing output
│   └── output/
├── benchmarking/
│   ├── polaris/cell/, polaris/liver/        # Polaris output for the cell line and liver
│   ├── starfish/cell/, starfish/liver/, starfish/brain/   # starfish input (experiment.json) and starfish_result/
│   ├── merlin/cell/, merlin/liver/          # MERlin Adaptivefilter_{FOV}.csv files for the cell line and liver
│   └── *.csv                                # benchmarking result tables (in this repository)
└── model_optimisation/<DATE>/               # output of the Guidestar_model optimisation scripts
```

Notes

* `MainScript_MERFISH_cell.py` and `MainScript_MERFISH_tissue.py` ask for the data folder when they start: select `Data/LM39_cell` or `Data/LM39_tissue`.
* The config files `genebitdict_cell.yml`, `genebitdict_liver.yml` and `genebitdict_brain.yml` hold `raw_folder`, `merfish_outpath` and (cell, liver) `colocalisation_outpath`, relative to the repository folder. After decoding, enter the name of your decoding output folder as `merfish_outpath`; the colocalisation and model scripts read it from there.
* `LM50GS_post_cellpose_analysis_all_methods_10px.R` is run from the repository folder and expects the Allen reference files (`expression_matrix.hdf5`, `metadata.csv`) there.
