
library(SingleCellExperiment)
library(Seurat)
library(scDesign3)
library(ggplot2)
library(patchwork)
library(dplyr)

reference <- read.csv("/Data/bdtnp.txt",sep = '\t')
scRNA <- read.csv("/Data/dge_normalized.txt",sep = '\t')
refmat <-as.matrix(reference)
refmat<-t(refmat)
#reference<-t(reference)
colnames(refmat)=c(1:3039)
bdtnp= as.data.frame(refmat)
loc <- read.csv("/Data/geometry.txt", sep=" ")
location = loc[1:3039,]
#cn = colnames(scRNA)
#rn = rownames(scRNA)
#scRNA= t(scRNA)
marker= c(colnames(reference))
marker[6] = 'Blimp-1'
marker[36] = 'E(spl)m5-HLH'
Z = scRNA[marker,]
Zmat = as.matrix(Z)
rownames(bdtnp)=marker

# bdtnp_obj<-CreateSeuratObject(counts = bdtnp)
# #colnames(reference) <- c(1:3039)
# scRNA_obj<-CreateSeuratObject(counts = Z)



#################### simulate ISH #################### 
xzcord = location[,c(1,3)]
spa = SingleCellExperiment(list(logcounts=bdtnp),colData=xzcord)


#set.seed(1)
my_data <- construct_data(
  sce = spa,
  assay_use = "logcounts",
  celltype = NULL,
  pseudotime = NULL,
  spatial = c("xcoord", "zcoord"),
  other_covariates = NULL,
  corr_by = "1"
)

my_marginal <- fit_marginal(
  data = my_data,
  mu_formula ="s(xcoord, zcoord, bs = 'gp', k= 200)",
  sigma_formula = "1",
  family_use = "gaussian",
  n_cores = 4,
  usebam = FALSE
)
my_copula <- my_fit_copula(
  sce = spa,
  assay_use = "logcounts",
  marginal_list = my_marginal,
  family_use ="gaussian",
  copula = "vine",
  n_cores = 4,
  DT=FALSE,
  input_data = my_data$dat
)


my_para <- extract_para(
  sce = spa,
  assay_use = "logcounts",
  marginal_list = my_marginal,
  n_cores = 1,
  family_use = c(rep("gaussian", 84)),
  new_covariate = my_data$new_covariate,
  data = my_data$dat
)


for(i in c(1:100)){
  set.seed((i))
  my_newcount <- simu_new(
    sce = spa,
    assay_use = "logcounts",
    mean_mat = my_para$mean_mat,
    sigma_mat = my_para$sigma_mat,
    zero_mat = my_para$zero_mat,
    quantile_mat = NULL,
    copula_list = my_copula$copula_list,
    n_cores = 4,
    family_use = c(rep("gaussian", 84)),
    input_data = my_data$dat,
    new_covariate = my_data$new_covariate,
    important_feature = my_copula$important_feature,
    filtered_gene = my_data$filtered_gene
  )
  newname = paste0('/Data/bdtnp',i,'.txt' )
  write.table(x = my_newcount,file = newname)
}
  



#################### simulate SCRNA #################### 
scRNA =scRNA[marker,]
cellname=colnames(scRNA)
celltype = c()
for(i in 1:length(cellname)){
  celltype[i] =  substr( cellname[i],14,15) 
}
celltype_df = data.frame(row.names=cellname,celltype=celltype)

sce = SingleCellExperiment(list(logcounts=scRNA),colData=celltype_df)
cell_type <- unique(colData(sce)$celltype)
sc_data <- construct_data(
  sce = sce,
  assay_use = "logcounts",
  celltype = "celltype",
  pseudotime = NULL,
  spatial = NULL,
  other_covariates = NULL,
  corr_by = "1"
)

sc_marginal <- fit_marginal(
  data = sc_data,
  mu_formula = "celltype",
  sigma_formula = "celltype",
  family_use = "gaussian",
  n_cores = 2,
  usebam = FALSE,
  parallelization = "pbmcmapply"
)

sc_copula <- my_fit_copula(
  sce = sce,
  assay_use = "logcounts",
  marginal_list = sc_marginal,
  family_use ="gaussian",
  copula = "vine",
  n_cores = 4,
  DT=FALSE,
  input_data = sc_data$dat
)


sc_para <- extract_para(
  sce = sce,
  assay_use = "logcounts",
  marginal_list = sc_marginal,
  n_cores = 4,
  family_use = c(rep("gaussian", 84)),
  new_covariate = sc_data$new_covariate,
  data = sc_data$dat
)


for(i in c(1:100)){
  set.seed(i+100)
  sc_newcount <- simu_new(
    sce = sce,
    assay_use = "logcounts",
    mean_mat = sc_para$mean_mat,
    sigma_mat = sc_para$sigma_mat,
    zero_mat = sc_para$zero_mat,
    quantile_mat = NULL,
    copula_list = sc_copula$copula_list,
    n_cores = 4,
    family_use = c(rep("gaussian", 84)),
    input_data = sc_data$dat,
    new_covariate = sc_data$new_covariate,
    important_feature = sc_copula$important_feature,
    filtered_gene = sc_data$filtered_gene
  )
  newname = paste0('/Data/dge_normalized',i,'.txt' )
  write.table(x = sc_newcount,file = newname)
}




