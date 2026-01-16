# LLOT_code
Python code for the LLOT cross-validation benchmark study. We use the Drosophila embryo dataset as a demonstration example due to its small size and ease of upload. For the other benchmark datasets, which are substantially larger (typically >1 GB), please consult the Data Availability section for details on obtaining the raw data.


## Drosophila Embryo: 
To reproduce the LOOCV benchmark result in Drosophia Embryo ISH data, please go to the Folder 'DrosophilaEmbryo'. The included 'Data' subfolder contain the data required by LLOT method. The 'llot.py' encodes the 'LLOT' class and all the needed helper function. To reproduce the result, you only need to run the 'LLOT_CV.py'. 

## Mouse Cerebellumn: 
To reproduce the 10-fold CV benchmark result in mouse cerebellum slide-seq data, please go to the Folder 'MouseCere'. The 'llot.py' encodes the 'LLOT' class. To reproduce the result, you only need to run the 'LLOT_CV.py'. 

## Mouse Hippocampus: 
To reproduce the 10-fold CV benchmark result in mouse hippocampus 10xVisium data, please go to the Folder 'MouseHippo'. The 'llot.py' encodes the 'LLOT' class. To reproduce the result, you only need to run the 'LLOT_CV.py'. 

## Mouse Brain: 
To reproduce the 10-fold CV benchmark result in mouse brain VisiumHD data, please go to the Folder 'MouseBrain'. We randomly subset the raw data and perform normalization by 'subset.R'. The 'llot.py' encodes the 'LLOT' class. To reproduce the result, you only need to run the 'LLOT_CV.py'. 

## Other data
Please go to the folder 'Other_in_supp' for some additional numerical study. 'celltype_info.ipynb' provides the code for reproducing numerical study in Section A1. Running 'scDesign_simulate_data.R' will give you 100 pairs of simulated datasets used in our supplement. 'Human_layer_covery.ipynb' and 'Cell_Type_deconv.ipynb' are code for visualization of layer recovery  and cell-type deconvolution study results, respectively. 





