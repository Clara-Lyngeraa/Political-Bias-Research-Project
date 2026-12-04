# 1. Clusterigng
# 1.1 Divide into two datasets Dsup and Dopp
# 1.2 Split replies using sentence tokenizer
# 1.3 Embed each sentence using S-BERT giving Esup and Eopp
# 1.4 Cluster Esup and Eopp using DBSCAN
# 2. Distilling tropes
# 2.1 Remove outliers
# 2.2 Find centroids of clusters
# 2.3 Use LLM to filter out non-tropes from tropes