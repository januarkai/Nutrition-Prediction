# Nutritional Content Estimation from Food Images

Multi-model computer vision project that estimates caloric and macronutrient content directly from overhead RGB food images using the [Nutrition5k dataset](https://www.kaggle.com/datasets/gillesokhin/nutrition5k-dataset).

---

## Models

| Model | Params | Strategy | Input size |
|---|---|---|---|
| **Simple CNN** | ~1.1M | Custom baseline | 256 × 256 |
| **MobileNetV2** | ~4.1M | Transfer learning (ImageNet) | 256 × 256 |
| **ViT-B/16** | ~87M | Fine-tuned (arXiv:2508.03996) | 224 × 224 |

All three models output **5 regression targets**: Calories (kcal), Mass (g), Fat (g), Carbohydrates (g), Protein (g).

Primary metric: **PMAE** (Percentage Mean Absolute Error, lower is better).

### Why ViT-B/16?
Selected from reference papers because it:
- Requires only 2D RGB — no depth sensor
- Uses freely available ImageNet pre-trained weights via `timm`
- Has the strongest reported accuracy among feasible options (~87M params, retrainable on 8–12 GB VRAM)

---

## Project Structure

```
nutrition/
├── README.md
├── requirements.txt
├── checkpoint/                        # saved model weights
│   └── <model_name>/
│       ├── <model_name>_best.pth
│       └── <model_name>_final.pth
├── dataset/
│   ├── nutrition5k_dataset.py         # Dataset class + DataLoader factory
│   └── dish_nutrition_values.csv      # ← place Nutrition5k files here
│   └── imagery/
│       └── realsense_overhead/
│           └── dish_<id>/rgb.png
├── docs/
├── logs/
│   ├── <model_name>/
│   │   ├── training_log.csv           # per-epoch metrics (auto-generated)
│   │   └── events.out.tfevents.*      # TensorBoard logs
│   ├── eda/eda.log
│   ├── preprocess/preprocess.log
│   ├── comparison.csv                 # final model comparison table
│   └── dataset_stats.json
├── model/
│   ├── simple_cnn.py
│   ├── mobilenetv2_nutrition.py
│   └── vit_nutrition.py
├── src/
│   ├── config.py                      # all hyperparameters
│   ├── utils.py                       # shared helpers
│   ├── eda.py                         # exploratory data analysis
│   ├── preprocess.py                  # preprocessing visualisation
│   ├── train.py                       # training loop
│   └── evaluate.py                    # inference + comparison table
└── visualization/
    ├── plot_results.py                # comparison + scatter/residual plots
    ├── training_curves.py             # training log plots
    ├── eda/                           # ← EDA images saved here
    ├── preprocessing/                 # ← preprocessing images saved here
    ├── training/<model_name>/         # ← training curve images saved here
    └── evaluation/<model_name>/       # ← scatter/residual images saved here
```

---

## Setup

```bash
# 1. Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt
```

### Dataset layout

Download from [Kaggle](https://www.kaggle.com/datasets/gillesokhin/nutrition5k-dataset) and place files inside `dataset/`:

```
dataset/
├── dish_nutrition_values.csv          # dish_id, calories, mass, fat, carb, protein
├── dish_ingredients.csv
├── ingredients_metadata.csv
└── imagery/
    └── realsense_overhead/
        └── dish_<id>/
            ├── rgb.png
            ├── depth_color.png
            └── depth_raw.png
```

> **No split files required.** The loader automatically generates a reproducible 80/20 train/test split (seed=42) from dishes that have imagery.

---

## Usage

### 1 — Exploratory Data Analysis

Run once before training to understand the dataset.

```bash
python src/eda.py --dataset_root dataset/
```

Saves to `visualization/eda/`:

| File | Contents |
|---|---|
| `01_target_distributions.png` | Histograms per nutrient, train vs test |
| `02_correlations.png` | Pearson correlation heatmap |
| `03_boxplots.png` | Outlier analysis per split |
| `04_scatter_matrix.png` | Pairplot of all 5 targets |
| `05_sample_images.png` | 12 random dish images with labels |
| `06_split_sizes.png` | Sample count bar chart + pie chart |
| `07_calorie_analysis.png` | Calories vs macros coloured by mass |
| `summary_stats.csv` | mean / std / min / max / skew per target per split |

### 2 — Preprocessing Visualisation

```bash
python src/preprocess.py --dataset_root dataset/
```

Saves to `visualization/preprocessing/`:

| File | Contents |
|---|---|
| `01_augmentation_samples.png` | Original + 4 augmented versions for 4 dishes |
| `02_channel_stats.png` | R/G/B mean & std: dataset vs ImageNet reference |
| `03_target_split_comparison.png` | Violin plots per nutrient, train vs test |
| `04_normalization_effect.png` | Raw vs z-score normalised histograms |

Also saves `logs/dataset_stats.json` with channel and target statistics.

### 3 — Training

```bash
python src/train.py --model simple_cnn   --dataset_root dataset/
python src/train.py --model mobilenetv2  --dataset_root dataset/
python src/train.py --model vit          --dataset_root dataset/
```

Optional overrides:

```bash
python src/train.py --model vit --epochs 60 --batch_size 16 --lr 1e-4 --no_amp
```

Each training run produces:
- `checkpoint/<model_name>/<model_name>_best.pth` — best checkpoint by PMAE
- `checkpoint/<model_name>/<model_name>_final.pth` — final epoch checkpoint
- `logs/<model_name>/training_log.csv` — per-epoch metrics
- `logs/<model_name>/events.out.tfevents.*` — TensorBoard logs
- `visualization/training/<model_name>/` — loss, PMAE, LR, and summary plots

Monitor training live with TensorBoard:

```bash
tensorboard --logdir logs/
```

### 4 — Evaluation

```bash
# Evaluate all trained models
python src/evaluate.py --dataset_root dataset/

# Evaluate a single model
python src/evaluate.py --dataset_root dataset/ --model vit
```

Saves to `visualization/evaluation/<model_name>/`:
- `scatter_per_target.png` — predicted vs true per nutrient with R²
- `residuals.png` — residual histograms per nutrient

Saves to `visualization/`:
- `model_comparison.png` — mean PMAE bar chart + per-nutrient grouped bars
- `pmae_heatmap.png` — per-nutrient PMAE heatmap across models
- `param_count.png` — model size comparison

Saves to `logs/comparison.csv` — full results table.

---

## Hyperparameters

All hyperparameters are in `src/config.py`.

| Setting | Simple CNN | MobileNetV2 | ViT-B/16 |
|---|---|---|---|
| Image size | 256 × 256 | 256 × 256 | 224 × 224 |
| Batch size | 64 | 32 | 16 |
| Epochs | 80 | 60 | 60 |
| Learning rate | 1e-3 | 1e-4 | 1e-4 |
| Scheduler | Cosine | Cosine | Cosine |
| Early stop patience | 20 | 20 | 20 |
| AMP | ✓ | ✓ | ✓ |
| Backbone warmup | — | 10 epochs | — |

---

## Training Environment

- Python 3.10 · PyTorch 2.x · torchvision · timm 0.9+
- GPU recommended (8+ GB VRAM for ViT-B/16)
- CPU training is supported but slow for ViT

---

## References

1. Howard, A. et al. — *MobileNetV2: Inverted Residuals and Linear Bottlenecks* (CVPR 2018)
2. Dosovitskiy, A. et al. — *An Image Is Worth 16x16 Words* (ICLR 2021)
3. Andrade et al. — *Investigating the Impact of Large-Scale Pre-training on Nutritional Content Estimation from 2D Images* (arXiv:2508.03996)
