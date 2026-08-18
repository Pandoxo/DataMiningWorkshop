# Data Mining Workshop Notebooks

A collection of hands-on lab notebooks covering core data mining and machine learning techniques, from classic pattern mining to modern embedding-based methods.

## Summary

| Notebook | Topic |
|---|---|
| `Association_rules_1.ipynb` | Association rule mining & market basket analysis |
| `classifier_example.ipynb` | Classification with decision trees on tabular data |
| `embeddings_workshop_lab_3.ipynb` | Text & image embeddings for similarity search |
| `lab11_dims_reduction_techniques.ipynb` | Dimensionality reduction & clustering on audio embeddings |
| `lab_12_clusters.ipynb` | Clustering & dimensionality reduction on image embeddings |

## What I learned

- **Association rules**: how to compute support, confidence, lift, and conviction by hand and in code, why the naive (power-set) itemset search doesn't scale, and how the Apriori algorithm prunes the search space. Applied this to market basket analysis for product placement / cross-selling use cases.
- **Classification**: building and evaluating a `DecisionTreeClassifier` on real-world tabular data (Census income and bank marketing datasets), including categorical encoding, handling missing values, class imbalance, and comparing accuracy/precision/recall/F1.
- **Embeddings**: what an embedding is and why "similar objects end up close together" in vector space; implemented custom text vectorizers (word/n-gram frequency counts, TF-IDF) and image vectorizers, then used vector similarity/distance metrics to run nearest-neighbor search over text (20 Newsgroups) and images (Caltech101).
- **Dimensionality reduction & clustering**: applied PCA, t-SNE, and UMAP to visualize high-dimensional embeddings (speech embeddings from Whisper and ECAPA, image embeddings from a pretrained CNN/ViT via `timm`), then clustered the reduced representations with K-Means, DBSCAN, and Gaussian Mixture Models, evaluating cluster quality with silhouette score, Davies-Bouldin index, and adjusted Rand index.
- Practical data wrangling skills: deduplication, stratified sampling to fix class disproportion, and interpreting when a pretrained model (e.g. Whisper) is well- vs. poorly-suited to a downstream task (speaker recognition vs. linguistic content).

## Tools & libraries used

- **Data handling**: `pandas`, `numpy`
- **Classic ML**: `scikit-learn` (decision trees, PCA, t-SNE, K-Means, DBSCAN, Gaussian Mixture, train/test split, encoders, metrics), `mlxtend` (Apriori, association rules), `xgboost`
- **Deep learning / embeddings**: `torch`, `torchvision`, `timm`, `transformers` (Whisper), `speechbrain` (ECAPA), `sentence-transformers`, `datasets`
- **Dimensionality reduction**: `umap-learn`
- **Audio**: `librosa`, `soundfile`
- **Visualization**: `matplotlib`, `seaborn`, `plotly`
- **Datasets**: 20 Newsgroups, Caltech101, Census Income (Adult), Bank Marketing, Mozilla Common Voice (via `datacollective`)
