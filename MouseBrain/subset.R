library(Seurat)
library(rhdf5)
library(ggplot2)
library(patchwork)
library(dplyr)
library(readr)
library(arrow)   # 读 parquet



pos <- arrow::read_parquet(file.path("Data/Data", "spatial/tissue_positions.parquet"))
head(pos); str(pos); names(pos)
pos_in <- pos %>% filter(in_tissue == 1)
pos_match<- pos_in[match(colnames(counts), pos_in$barcode), ]




ggplot(pos_match, aes(x = pxl_col_in_fullres, y = pxl_row_in_fullres)) +
  geom_point(size = 0.2) +
  scale_y_reverse() +  # 图像坐标y方向通常要反转
  coord_equal() +
  theme_void()





setwd("/Users/junhaozhu/Code/SpatialRNA/Code_Biometrics/VHD")
data_dir <- "Data/Data/filtered_feature_bc_matrix"

counts <- Read10X(data.dir = data_dir)

# 看看维度（基因 × bin）
dim(counts)


library(Matrix)

# 对每个 bin（列）求总 read counts
bin_counts <- Matrix::colSums(counts)

# 最少的那个 bin 的总 reads 数
min(bin_counts)
# 创建 Seurat 对象
seurat_obj <- CreateSeuratObject(counts = counts,min.features = 5)

seurat_obj =  NormalizeData(seurat_obj , normalization.method = "LogNormalize", scale.factor = 1e4)
seurat_obj =FindVariableFeatures(seurat_obj ,nfeatures = 1000)
spatial_gene = VariableFeatures(seurat_obj)



# sketch <- SketchData(seurat_obj,ncells = 5000, method = "Uniform",seed = 666)
# sketch_barcodes <- Cells(sketch)
# pos_sketch <- pos_match %>%
#   filter(barcode %in% sketch_barcodes)
# 
# sketch<-subset(sketch, features = spatial_gene)

sketch2 <- SketchData(seurat_obj,ncells = 10000)
sketch_barcodes2 <- Cells(sketch2)
pos_sketch2 <- pos_match %>%
  filter(barcode %in% sketch_barcodes2)

sketch2<-subset(sketch2, features = spatial_gene)


ggplot(pos_sketch2, aes(x = pxl_col_in_fullres, y = pxl_row_in_fullres)) +
  geom_point(size = 0.2) +
  scale_y_reverse() +  # 图像坐标y方向通常要反转
  coord_equal() +
  theme_void()


set.seed(123)  

# 获取所有 cell 名称
cells_sk <- Cells(sketch2)

# 随机打乱顺序
cells_sk <- sample(cells_sk)

# 按一半分组
n <- length(cells_sk)
half <- floor(n / 2)

cells_1 <- cells_sk[1:half]
cells_2 <- cells_sk[(half + 1):n]

# 创建两个新的 Seurat 对象
obj_1 <- subset(sketch2, cells = cells_1)
obj_2 <- subset(sketch2, cells = cells_2)

set.seed(123) 
# A_null = exp(rnorm(1000))
# b_null = runif(1000, min = 0, max = 1)
#
mat <- obj_2@assays$sketch@layers$data
ng  <- nrow(mat)
nc <- ncol(mat)
A <- exp(rnorm(ng))                      # A_i ~ e^{N(0,1)}
b <- runif(ng, min = 0, max = 1)    # b_i ~ U(-0.5,0.5)

mat2 <- Diagonal(x = A) %*% mat

mat2 <- as.matrix(mat2)
mat2 <- sweep(mat2, 1, b, "+")
rownames(mat2) <- rownames(obj_2)
colnames(mat2) <- colnames(obj_2)

df <- as.data.frame(mat2)
df <-t(df)
# 检查
dim(df)
#mat2 <- pmax(mat2, 0)
 
# cellmat2<-Matrix(mat2, sparse = TRUE,)
# 
# obj_3 <- subset(sketch2, cells = cells_2)
# obj_3@assays$sketch@layers$data<-cellmat2


spamat <- t(as.matrix(GetAssayData(obj_1, slot = "data", assay = "RNA")))

pos_spa<- pos_match %>%
  filter(barcode %in% cells_1)

pos_spa<- pos_spa[match(rownames(spamat), pos_spa$barcode), ]

ggplot(pos_spa, aes(x = pxl_col_in_fullres, y = pxl_row_in_fullres)) +
  geom_point(size = 0.2) +
  scale_y_reverse() +  # 图像坐标y方向通常要反转
  coord_equal() +
  theme_void()

pos_spa = pos_spa[,c(1,5,6)]


write.csv(pos_spa ,
          file = "Data/locations.csv",
          row.names = FALSE,
          quote = FALSE)

write.csv(spamat,
          file = "Data/spatial.csv",
          row.names = TRUE,
          quote = FALSE)

write.csv(df,
          file = "Data/scRNA.csv",
          row.names = TRUE,
          quote = FALSE)






##### 





# scrna = read.csv("raw/scRNA_count.txt",sep = '\t')
# 
# rownames(scrna) = scrna[,1]
# scrna = scrna[,-1]
# 
# dge_Seurat =CreateSeuratObject(scrna, min.features = 200)
# 
# dge_Seurat=  NormalizeData(dge_Seurat, normalization.method = "LogNormalize", scale.factor = 1e4)
# dge_Seurat=FindVariableFeatures(dge_Seurat,nfeatures = 1000)
# 
# 
# scrna_top <- VariableFeatures(dge_Seurat) 
# dge_Seurat <- subset(dge_Seurat, features = scrna_top)
# mat_topgene = t(as.matrix(GetAssayData(dge_Seurat, slot = "data", assay = "RNA")))
# dim(mat_topgene)
# write.csv(mat_topgene,
#           file = "Data/scRNA_topgene.csv",
#           row.names = TRUE,
#           quote = FALSE)





# 
# spatial_processed <- read.csv('raw/preprocess.txt',sep = '\t')
# colpre <- colnames(spatial_processed)
# gene_intersect_li <- intersect(colpre , spatial_gene)
# gene_intersect_li <- unique(gene_intersect)

spaital_raw<- read.csv('raw/Spatial_count.txt',sep = '\t')
spatial_raw<-t(spaital_raw)
spa_Seurat =CreateSeuratObject(spatial_raw, min.features = 5)
spa_Seurat=  NormalizeData(spa_Seurat, normalization.method = "LogNormalize", scale.factor = 1e4)
spa_Seurat=FindVariableFeatures(spa_Seurat,nfeatures = 1000)



spatial_gene = VariableFeatures(spa_Seurat)
gene_intersect <- intersect(scrna_top, spatial_gene)
gene_intersect <- unique(gene_intersect)


spa_Seurat_sub <- subset(spa_Seurat, features = gene_intersect)
spamat <- t(as.matrix(GetAssayData(spa_Seurat_sub, slot = "data", assay = "RNA")))

set.seed(123)  # 保证可复现
permute <- sample(colnames(spamat))    # 随机打乱基因名
spamat_perm <- spamat[, permute]  
# 保存为 CSV


write.csv(as.data.frame(spamat_perm),
          file = "Data/visium.csv",
          row.names = TRUE,
          quote = FALSE)



mat_perm =mat_topgene[,permute]

write.csv(as.data.frame(mat_perm),
          file = "Data/scRNA_cv.csv",
          row.names = TRUE,
          quote = FALSE)


