# Guidestar: a spike-in approach to evaluate and improve RNA detection accuracy in imaging-based spatial transcriptomics


### Jazlynn Xiu Min Tan\*, Lurong Wang, Wan Yi Seow, Jeeranan Boonruangkan, Mike Huang, Jiamin Toh, Xinrui Zhou, Kok Hao Chen, Nigel Chou

## Overview

Guidestar is a method to validate and improve RNA spot-decoding in combinatorial FISH assays (MERFISH, CosMx, Xenium, Split-FISH, SeqFISH etc.).

Guidestar uses a system of spike-in controls (a subset of RNA transcripts labeled with additional probes and imaged separately as ‘guide bits’) integrated with combinatorial FISH assays. The GUIDESTAR data can be used to validate existing decoding approaches and act as a ground truth dataset for developing machine-learning models that distinguish true from false RNA calls. 

<!--
Guidestar improves decoding accuracy, as measured by F1 score, in cell-line samples. It also generalized well to tissue samples.
-->

Further details are described in this paper: (link will be added when published).

## Prerequisites <a name="prereqs"></a>

### System requirements: <a name="sysreqs"></a>

Machine with 16 GB of RAM. No non-standard hardware is required.

### Software requirements: <a name="softreqs"></a>

Packages required for this software are found in environment.yml

<!--
## License <a name="lic"></a>

This project is licensed under ...
-->

## Getting Started <a name="getstart"></a>

   
### Installation <a name="install"></a>

1. Download and install [Anaconda](https://www.anaconda.com/distribution/#download-section).
2. Clone this repository and create the conda environment from `environment.yml`:

       (base) $ git clone https://github.com/nigelchou/Guidestar.git
       (base) $ cd Guidestar
       (base) $ conda env create --name Guidestar --file=environment.yml
       (base) $ conda activate Guidestar

3. To run the Jupyter notebooks, install Jupyter in the same environment:

       (Guidestar) $ conda install -c conda-forge jupyter

### Data folder and `main_dir` <a name="data"></a>
All scripts and notebooks read their data from the [Data](Data) folder of this repository, through one variable defined at the top of each file:
```
main_dir = os.environ.get('GUIDESTAR_MAIN_DIR', '..')
```
By default `main_dir` is the repository folder (`'.'`, `'..'` or `'../..'`, depending on where the file sits), so no path needs editing once the data are placed in `Data/` as described in [Data/README.md](Data/README.md). Run each script or notebook from the folder it is in, with the repository folder on the Python path (IDEs such as PyCharm and Spyder do this when the repository is opened as the project). To keep the data elsewhere, set the environment variable `GUIDESTAR_MAIN_DIR` to the folder that contains `Data/`.

### Datasets <a name="datasets"></a>

| Folder | Library | Sample | FOVs |
|---|---|---|---|
| `Data/LM39_cell` | LM39 (mouse liver gene library) | AML-12 mouse hepatocyte cell line | 25 |
| `Data/LM39_tissue` | LM39 (mouse liver gene library) | Mouse liver tissue | 49 |
| `Data/20250728_Lm50GS_mbrain_3cT3` | LM50GS (mouse brain gene library) | Mouse brain tissue | 86 |

LM39 and LM50GS are the MERFISH probe libraries used in this study: LM39 targets mouse liver genes and LM50GS targets mouse brain genes.

### Blank Fraction Threshold Decoding <a name="BFT"></a>
Run [MainScript_MERFISH_cell](MainScript_MERFISH_cell.py) to perform decoding of MERFISH data with blank fraction thresholding to filter spots. You will be prompted to select your data directory, which should contain the raw images together with the calibration and codebook folders, as shown below. More details and descriptions of the different steps are provided as comments within the scripts.

#### Data folder structure

    Data
    └── LM39_cell                          # one folder per dataset (LM39_tissue for liver)
        ├── calibration/                   # in this repository
        ├── codebook/                      # in this repository: codebook_data.tsv, fpkm_data.tsv
        ├── Cy5_00_00.dax, Cy5_00_00.inf   # raw images: download from Zenodo
        ├── ...
        └── output/                        # created by the pipeline
            ├── user_25FOVs_mag0_10_lc400_DATE_TIME/   # decoding output (one folder per run)
            └── colocalisation/                        # colocalisation csv files

The full layout for all three datasets is in [Data/README.md](Data/README.md).

Please edit user_params with parameters relevant to your data:
```
# example for cell line data

user_params["roi"] = None 
user_params["correct_distortion"] = True # True/False (must have calibration file for True)

user_params["stages_to_plot"] = [] # "raw","fieldcorr","chrcorr"
user_params["image_grid"] = (4, 7)
user_params["fovstr_length"] = 2
user_params["hyb_list"] = [9,8,7,6,5,4,2,3,9,8,7,6,5,4,3,2]
user_params["type_list"] = ['Cy7']*8 +['Cy5']*8
user_params["num_bits"] = 16
user_params["reference_bit"] = 0

user_params['fovs_to_process'] = list(range(25))
```

[MainScript_MERFISH_cell](MainScript_MERFISH_cell.py) and [MainScript_MERFISH_tissue](MainScript_MERFISH_tissue.py) contain the parameters to reproduce the data described in this paper. 

### Guidestar colocalisation
Run [Colocalisation_Main_v1](Guidestar_colocalisation/Colocalisation_Main_v1.py) to perform detection and colocalisation of Guidestar spots. This produces the training data as well as MERFISH (for the full library) data in csv format which will be used for model training and application. Input parameters should be edited with respect to your data:
```
# example for cell line data
dataset_name = 'Cell_LM39_25FOVs'
info_path = '../genebitdict_cell.yml'
fpkm_path = '../Data/LM39_cell/codebook/fpkm_data.tsv'
nfov = 25
```

The data folders are set once per dataset, at the top of the `.yml` file given by `info_path`, and are read from there by the colocalisation and model scripts:
```
raw_folder: 'Data/LM39_cell/'                                                   # raw images, calibration and codebook
merfish_outpath: 'Data/LM39_cell/output/user_25FOVs_mag0_10_lc400_DATE_TIME/'   # decoding output folder: change this to your own run
colocalisation_outpath: 'Data/LM39_cell/output/colocalisation/'                 # colocalisation csv files
```
After decoding your own data, enter the name of the output folder that was created as `merfish_outpath`. No other path needs to be changed.

If you would like to use your own data, you will need to create a `.yml` file (insert filepath under `info_path`) with details on corresponding hybridisation rounds and channels for Guidestar genes, as well as the threshold setting for spot detection. Spot detection uses `skimage`'s `peaklocalmax` function (see more [here](https://scikit-image.org/docs/stable/api/skimage.feature.html#skimage.feature.peak_local_max). The threshold setting in the `.yml` file will be used as the `threshold_rel` parameter in `peaklocalmax`. We have provided example files [genebitdict_cell.yml](genebitdict_cell.yml) and [genebitdict_liver.yml](genebitdict_liver.yml).  

If you would like to perform further validation described in our paper, please use the following scripts:
* visualisation: [Colocalisation_Visualisation_v1](Guidestar_colocalisation/Colocalisation_Visualisation_v1.py)
* colocalisation distance optimisation: [NegativeControlColocalisation](Guidestar_colocalisation/NegativeControlColocalisation.py) to generate data and [SuppFig2_colocalisationdistance](Figures/SuppFig2_colocalisationdistance.ipynb) to generate the figure
* misidentification rate tuning: [Colocalisation_Main_extendedmisid_v1](Guidestar_colocalisation/Colocalisation_Main_extendedmisid_v1.py) to generate data and [Fig2b_misidratevalidation](Figures/Fig2b_misidratevalidation.py) to generate the figure

### Training and applying your own Guidestar model
To train your own Guidestar model, please use [TestSetResults](Guidestar_model/TestSetResults.py). See [Fig2def_Cell_testsetresults](Figures/Fig2def_Cell_testsetresults.py) for an example. This step requires the csv files with suffix `'_GuidestarGenes_training.csv'` and `'_MerfishData.csv'` generated in [Colocalisation_Main_v1](Guidestar_colocalisation/Colocalisation_Main_v1.py).

### Mouse brain dataset (LM50GS)
The mouse brain dataset uses a different microscope and image format, so it has its own scripts. Run them in this order:

1. Decoding: [MainScript_MERFISH_LM50GS_mbrain_analysis](MainScript_MERFISH_LM50GS_mbrain_analysis.py)
2. Colocalisation: [Colocalisation_Main_v1_LM50GS_0728mBrain_set1](Guidestar_colocalisation/Colocalisation_Main_v1_LM50GS_0728mBrain_set1.py), with [NegativeControlColocalisation_LM50](Guidestar_colocalisation/NegativeControlColocalisation_LM50.py) for the colocalisation distance. Both read [genebitdict_brain.yml](genebitdict_brain.yml).
3. Model optimisation: [NumberOfGuideGenes_LM50GS_mbrain](Guidestar_model/NumberOfGuideGenes_LM50GS_mbrain.py), [ImbalanceSamplingMethod_LM50GS](Guidestar_model/ImbalanceSamplingMethod_LM50GS.py), [FeatureSelection_LM50GS](Guidestar_model/FeatureSelection_LM50GS.py), [HyperparameterOptimization_LM50GS](Guidestar_model/HyperparameterOptimization_LM50GS.py)
4. Cell segmentation and cell typing:
   * [step0_registration_to_dapi](Benchmarking/step0_registration_to_dapi.ipynb) and [Code_single_frame_LM50GS_ome_to_cellpose](Benchmarking/Code_single_frame_LM50GS_ome_to_cellpose.ipynb) prepare the per-FOV DAPI images.
   * Cell masks were segmented from the per-FOV DAPI images using Cellpose-SAM (Cellpose v4.0.8, cpsam model). The model was fine-tuned on 10 manually annotated FOVs from the dataset, and segmentation quality was assessed by visual inspection of masks overlaid on the DAPI signal per FOV. The masks are deposited with the brain data.
   * [LM50GS_spot_assignment_final_ver2](LM50GS_spot_assignment_final_ver2.py) dilates the masks by 10 pixels to approximate cell boundaries and assigns the spots called by each method to cells based on centroid containment within the dilated masks. Cell centroids and areas are extracted with `skimage.measure.regionprops`.
   * [LM50GS_post_cellpose_analysis_all_methods_10px.R](LM50GS_post_cellpose_analysis_all_methods_10px.R) performs clustering and cell type annotation (Seurat, SingleR).

**Reference data for cell typing used in the paper:** \
`LM50GS_post_cellpose_analysis_all_methods_10px.R` uses the Allen Institute
Mouse Whole Cortex and Hippocampus 10x dataset (Yao et al., 2021, Cell,
https://doi.org/10.1016/j.cell.2021.04.021) as the SingleR reference.

Download these two files from
https://brain-map.org/our-research/cell-types-taxonomies/cell-types-database-rna-seq-data/mouse-whole-cortex-and-hippocampus-10x
and place them in the repository folder:

* `expression_matrix.hdf5` (gene expression matrix)
* `metadata.csv` (cell metadata, including cell-type labels)

Downloaded on 29 December 2025. Use of these data is subject to the Allen Institute
Terms of Use (https://alleninstitute.org/terms-of-use/).

### Benchmarking against other decoding methods
* Polaris: notebooks in [Benchmarking/Polaris](Benchmarking/Polaris). A DeepCell access token is required; set your own in the line `os.environ["DEEPCELL_ACCESS_TOKEN"]`.
* starfish: notebooks in [Benchmarking/starfish](Benchmarking/starfish).
* MERlin: parameter files in [Benchmarking/MERlin](Benchmarking/MERlin), followed by [MERlinAdaptiveFilter](Benchmarking/MERlinAdaptiveFilter.ipynb) and [adaptive_scores_post_merlin_processing](Benchmarking/adaptive_scores_post_merlin_processing.ipynb).
* Edge cropping before comparison: [edge_crop_polaris_bef_spot_assignm](Benchmarking/edge_crop_polaris_bef_spot_assignm.py), [edge_crop_starfish_bef_spot_assignm](Benchmarking/edge_crop_starfish_bef_spot_assignm.py).
* Colocalisation of each method's calls with Guidestar: `Colocalisation_Main_polaris_*` and `Colocalisation_Main_MERlin_*` in [Guidestar_colocalisation](Guidestar_colocalisation), which read [genebitdict_cell.yml](genebitdict_cell.yml), [genebitdict_liver.yml](genebitdict_liver.yml) and [genebitdict_brain.yml](genebitdict_brain.yml).

These tools are not part of `environment.yml`. Install each in its own environment following its documentation: Cellpose (v4.0.8), DeepCell Polaris (`deepcell-spots`), starfish, MERlin, and R with Seurat and SingleR.

### Reproducing manuscript figures
All data and code for the figures can be found in [DataForFigures](DataForFigures) and [Figures](Figures) respectively.

| Figure | Script in [Figures](Figures) |
|---|---|
| Fig. 1b | `Fig1b_exampleimages.ipynb` |
| Fig. 1d | `Fig1d_SuppFig2_colocalisationpercentage.py` |
| Fig. 2b | `Fig2b_misidratevalidation.py` |
| Fig. 2d-f | `Fig2def_Cell_testsetresults.py` |
| Supp. Fig. 1 | `SuppFig1_exampleimages.ipynb`, `SuppFig1_SNRestimation.ipynb` |
| Supp. Fig. 2, 3 | `SuppFig2_colocalisationdistance.ipynb` |
| Supp. Fig. 4 | `SuppFig4_PRcurves.ipynb` |
| Supp. Fig. 5, 6 | `Fig2def_Cell_testsetresults.py` (cell), `SuppFig5-6_Tissue_testsetresults.py` (liver) |
| Supp. Fig. 7 | `SuppFig7_LM50GS_images.ipynb`; panels b, c from `NumberOfGuideGenes_LM50GS_mbrain.py` and `ImbalanceSamplingMethod_LM50GS.py` in [Guidestar_model](Guidestar_model) |
| Supp. Fig. 8, 12 | `SuppFig8_12_starfish_polaris_LM50GS_final999.ipynb` |
| Supp. Fig. 9 | `SuppFig9_region_cell_count_10px_final_ver.ipynb` |
| Supp. Fig. 10 | `SuppFig10_starfish_polaris_LM39_cell_final999.ipynb` |
| Supp. Fig. 11 | `SuppFig11_starfish_polaris_LM39_tissue_final999.ipynb` |
| Supp. Fig. 13 | `SuppFig13.ipynb` |

## Data availability

Raw images are deposited on Zenodo: cell line and liver (LM39) at [DOI to be added]; mouse brain (LM50GS), including DAPI images, at [DOI to be added]. Calibration, codebook and FPKM files are included in [Data](Data). Intermediate decoding and colocalisation outputs are not deposited and are regenerated by running the pipeline.

## Contributing

Bug reports, questions, requests for enhancements or other contributions
can be raised at the [issue
page](<https://github.com/nigelchou/Guidestar/issues>).

## Authors <a name="authors"></a>

* **Jazlynn Tan** (https://github.com/JazlynnXM-Tan)

## Acknowledgments <a name="ack"></a>

* **Lurong Wang**  (https://github.com/lurongw)
* **Mike Huang**  (https://github.com/mikejhuang)
* **Nigel Chou**  (https://github.com/chousn)
* **Kok Hao Chen**  (https://github.com/kchen23)
