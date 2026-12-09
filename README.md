# ML for materials science

Five small, self-contained Python scripts that teach core machine learning methods on a materials task: telling FCC, BCC and HCP crystal structures apart from Steinhardt bond-orientational order parameters.

## Modules

| Folder | Script | Content |
|--------|--------|---------|
| `01_tiny_language_model/` | `tiny_lm.py` | Tiny transformer-style next-word model in NumPy only |
| `02_pca/` | `pca.py` | PCA from scratch, checked against scikit-learn |
| `03_supervised_classification/` | `classification.py` | Logistic regression and decision tree |
| `04_neural_network/` | `neural_network.py` | Keras MLP (64-32-3, softmax), plus a short note on active learning |
| `05_unsupervised_clustering/` | `kmeans_clustering.py` | K-Means, scored with ARI and NMI against the true labels |

## Quick start

```bash
git clone https://github.com/akmal523/ml-materials
cd ml-materials
pip install -r requirements.txt
cd 03_supervised_classification
python classification.py
```

Run each script from its own folder (data and results are read and written through `../data` and `../results`). TensorFlow is needed only for module 4. Each script writes a results text file and its plots to `results/`.

## Layout

```
data/            structure_data.csv (q2, q4, q5, q6, q8, label), synthetic_pca_data.csv (x1, x2)
01_... 05_...    one script per module
results/         generated output
requirements.txt
```

## Data

The CSV files are small teaching datasets. `data/README.txt` describes the columns. Module 1 needs no data.

## License

No license file yet.
