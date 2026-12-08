# Image Memorability Prediction

Final project for Artificial Neural Networks and Deep Learning

In this project, we investigate whether neural networks can predict image memorability using the Lamem Dataset.

**Blog post:** [What Makes an Image Memorable? Exploring Visual Memory Through Neural Networks](https://medium.com/@haileychongedu/what-makes-an-image-memorable-exploring-visual-memory-through-neural-networks-a316c0fd67b5)

## Dataset
We use [LaMem (Large-scale Imagery Memorability)] (https://opendatalab.com/OpenDataLab/LaMem/cli/main), which contains 58.741 images with human memorability scores. We use predefined split 1 (45,000 training, 3,741 validation and 10,000 test images).

## Repository Contents

- Baseline models
- CNN trained from scratch
- DenseNet121 transfer learning and fine-tuning
- MobileNetV2 (work in progress)
- Feature interpretation using PCA and K-means clustering
- Memorability predictions on our own study abroad photographs 

## Running the Notebooks

All experiments were done on google Colab/Drive, so trying to run the notebooks in a different environment may cause some errors. 

However, to make our experiments accessible without requiring extensive retraining, we provide selected trained model checkpoints in the models/ directory.
The saved checkpoints can be loaded using tf.keras.models.load_model()

The results/ directory contains the culmination of our recorded training histories, validation scores, test predictions and feature interpretation results.

(for matthias) If there are any additional checkpoints or configurations that are of interest, please let us know 

## Blog figures
The `blog_figures/` folder contains the 11 analytical figures for the blog, in order of appearance. To reproduce a figure, open the linked notebook, run the required setup and preceding cells, and locate the code block indicated next to the figure name (or do a command-f search for the code listed). Cell numbers count all cells (including Markdown cells), starting at 1. 

| Figure | Notebook and code block | How it was created |
| --- | --- | --- |
| [01_lamem_examples.png](blog_figures/01_lamem_examples.png) | [cnn_from_scratch.ipynb](training/cnn_from_scratch.ipynb), cell 16 (`images, scores = next(iter(train_ds))`) | Displays five training images with their human memorability scores. |
| [02_training_distribution.png](blog_figures/02_training_distribution.png) | [cnn_from_scratch.ipynb](training/cnn_from_scratch.ipynb), cell 9 (`plt.hist(train_df.score, bins=25, ...)`) | Histogram of the training set's memorability scores. |
| [03_baselines.png](blog_figures/03_baselines.png) | [blog_figures.ipynb](blog_figures.ipynb), search for `baselines.png` | Compares the test Spearman correlations of the traditional machine learning baseline models using results from `results/results_table.csv`. |
| [04_cnn_validation.png](blog_figures/04_cnn_validation.png) | [cnn_from_scratch.ipynb](training/cnn_from_scratch.ipynb), search for `cnn_results.plot(...)` | Horizontal bar chart comparing scratch CNN validation Spearman scores. |
| [05_densenet_validation.png](blog_figures/05_densenet_validation.png) | [densenet_training.ipynb](training/densenet_training.ipynb), search for `densenet_results.plot(...)` | Horizontal bar chart comparing frozen DenseNet validation Spearman scores. |
| [06_densenet_test.png](blog_figures/06_densenet_test.png) | [blog_figures.ipynb](blog_figures.ipynb), search for `plt.savefig(FIG_DIR + '/densenet_test.png', dpi=200)` | Bar chart of recorded test Spearman scores for six randomly initialized, pretrained and fine-tuned DenseNet configurations. |
| [07_personal_categories.png](blog_figures/07_personal_categories.png) | [cph_photo_scores.ipynb](cph_photo_scores.ipynb), search for `cph_by_category.png` | Predicted memorability of the 90 photographs, grouped by category, with category averages. |
| [08_personal_top_bottom.png](blog_figures/08_personal_top_bottom.png) | [cph_photo_scores.ipynb](cph_photo_scores.ipynb), search for `cph_top_bottom.png` | Five highest and five lowest predicted memorability photographs using pretrained DenseNet. |
| [09_pretrained_clusters.png](blog_figures/09_pretrained_clusters.png) | [feature_interpretation.ipynb](feature_interpretation.ipynb), search for `show_closest_examples(dense_pretrained_df, dense_pretrained_scaled)` | Five images nearest each cluster centroid; rows for clusters 3 and 7 selected from the full grid. |
| [10_regression_head_clusters.png](blog_figures/10_regression_head_clusters.png) | [feature_interpretation.ipynb](feature_interpretation.ipynb), search for `dense_learned_cluster_examples.png` | Five randomly sampled images per cluster; rows for clusters 2 and 4 selected from the full grid. |
| [11_regression_head_pca.png](blog_figures/11_regression_head_pca.png) | [feature_interpretation.ipynb](feature_interpretation.ipynb), search for `dense_learned_pca.png` | Two-dimensional PCA projection of regression-head features, colored by human memorability score. |
