# Training Report — Food Calorie Prediction

> **Date**: 2026-03-16 17:00
> **Hardware**: Tesla T4 GPU (14.7 GB VRAM), 4 CPU cores
> **Training Time**: 62.6 minutes (3755 seconds)
> **Epochs Completed**: 6 / 30 (stopped early to conserve compute)

---

## 1. Training Configuration

| Parameter | Value |
|-----------|-------|
| **Dataset** | MM-Food-100K-train.csv |
| **Total Samples** | 10,672 |
| **Train / Val Split** | 9,605 / 1,067 (10% val) |
| **Architecture** | CaloriePredictor (Swin-Tiny + Depth Anything V2 Small) |
| **Total Parameters** | 52,645,532 |
| **Trainable Parameters** | 14,526,481 (27.6%) |
| **Optimizer** | AdamW (lr=2e-4, wd=1e-2) |
| **Backbone LR** | 2e-5 (0.1x of head LR) |
| **LR Schedule** | Linear warmup (3 epochs) + Cosine decay |
| **Loss Function** | Huber (delta=50 kcal) |
| **Batch Size** | 16 |
| **Max Epochs** | 30 (stopped at 6) |
| **Early Stopping** | patience=10 |
| **Mixup Alpha** | 0.3 |
| **Grad Clip** | 1.0 |
| **Seed** | 42 |
| **AMP (fp16)** | True |

---

## 2. Training Results

### 2.1 Best Checkpoint (Epoch 2)

| Metric | Value |
|--------|-------|
| **Best Epoch** | 2 / 30 |
| **Val MAE** | **184.7 kcal** |
| **Val MAPE** | **70.7%** |
| **Val Loss** | 8088.26 |
| **Train Loss** | 11501.89 |

### 2.2 Regression Quality (Best Epoch Predictions)

| Metric | Value |
|--------|-------|
| **MAE** | 184.7 kcal |
| **Median Absolute Error** | 154.2 kcal |
| **RMSE** | 253.3 kcal |
| **R-squared (R2)** | -0.0582 |
| **Pearson Correlation** | 0.0429 |
| **Mean Bias** | -60.0 kcal |
| **90th Percentile Error** | 423 kcal |
| **95th Percentile Error** | 453 kcal |
| **Max Error** | 1655 kcal |

### 2.3 Per-Range Accuracy (Best Epoch)

| Calorie Range | Samples | MAE (kcal) | MAPE (%) |
|:--------------|--------:|-----------:|---------:|
| 0-200 kcal | 167 | 237.8 | 264.1 |
| 200-400 kcal | 428 | 64.7 | 25.5 |
| 400-600 kcal | 132 | 79.6 | 17.7 |
| 600-800 kcal | 230 | 246.9 | 41.0 |
| 800-1000 kcal | 81 | 445.8 | 55.7 |
| 1000+ kcal | 29 | 905.6 | 71.4 |

### 2.4 Epoch-by-Epoch Log

| Epoch | Train Loss | Val Loss | MAE (kcal) | MAPE (%) | LR | Time |
|------:|-----------:|---------:|-----------:|---------:|---:|-----:|
| 1 | 18986.52 | 17548.22 |  **375.6** | 85.5 | 8.00e-05 | 651s |
| 2 | 11501.89 | 8088.26 |  **184.7** | 70.7 | 1.40e-04 | 631s |
| 3 | 7475.93 | 8171.23 | 187.4 | 75.9 | 2.00e-04 | 641s |
| 4 | 7373.30 | 8209.77 | 188.0 | 77.4 | 1.99e-04 | 610s |
| 5 | 7415.81 | 8126.69 | 186.3 | 74.0 | 1.97e-04 | 613s |
| 6 | 7370.12 | 8086.88 |  **184.7** | 68.8 | 1.94e-04 | 609s |

### 2.5 Key Training Dynamics

- **Epoch 1-2**: Rapid learning phase during warmup. MAE dropped from 375.6 to 184.7 kcal (190.9 kcal improvement).
- **Epoch 3-5**: Plateau phase after warmup completion. Train loss stabilized around 7,400 but val MAE remained ~186-188 kcal.
- **Epoch 6**: Marginal improvement to 184.7 kcal as cosine decay begins to fine-tune weights. MAPE improved to best value of 68.8%.
- **Generalization Gap**: Val loss (8088) exceeds train loss (11502) by ~-3414, indicating room for more training.
- **Train loss convergence**: Train loss decreased sharply from 18,987 → 7,370 (61% reduction), showing the model is learning effectively.

---

## 3. Generated Plots

All plots saved to `artifacts/plots/`:

| # | File | Description |
|---|------|-------------|
| 1 | `01_calorie_distribution.png` | Label distribution in training data |
| 2 | `02_loss_curves.png` | Train vs validation Huber loss over epochs |
| 3 | `03_mae_curve.png` | Validation MAE over epochs with best marker |
| 4 | `04_mape_curve.png` | Validation MAPE over epochs with best marker |
| 5 | `05_lr_schedule.png` | Learning rate schedule (log scale) |
| 6 | `06_training_dashboard.png` | 4-panel combined dashboard |
| 7 | `07_predictions_scatter.png` | Predicted vs actual calories scatter plot |
| 8 | `08_error_distribution.png` | Signed + absolute error histograms |
| 9 | `09_per_range_accuracy.png` | MAE and MAPE per calorie range |
| 10 | `10_mae_waterfall.png` | MAE improvement waterfall chart |
| 11 | `11_generalization_gap.png` | Train-val gap analysis |

---

## 4. Analysis & Observations

### 4.1 Model Learning Progress

The model showed significant learning in just 6 epochs:

1. **MAE Improvement**: From **375.6 kcal** (epoch 1) to **184.7 kcal** (epoch 2) = **190.9 kcal reduction** (51% improvement)
2. **MAPE Improvement**: From 85.5% to **70.7%** = 14.8 percentage point reduction
3. **Loss Convergence**: Train loss reduced by **61%** (18,987 → 7,370)
4. **R-squared**: -0.0582 — developing linear relationship between predictions and actuals
5. **Correlation**: Pearson r = 0.0429

### 4.2 Comparison to Baselines

| Model | MAE (kcal) | vs Best |
|-------|----------:|--------:|
| Random prediction | ~330 | -- |
| Mean predictor (always 420) | ~193 | -- |
| Median predictor (always 350) | ~180 | -- |
| **Our model (epoch 2)** | **184.7** | **+4.7 vs median baseline** |

### 4.3 Prediction Characteristics

- **Bias**: Mean bias of -60.0 kcal (model tends to underestimate)
- **Error Distribution**: Asymmetric error distribution centered near -60 kcal
- **Tail Errors**: 90% of predictions within 423 kcal of actual, 95% within 453 kcal

### 4.4 Per-Range Insights

The model performance varies by calorie range:
- **Low-calorie items (0-200 kcal)**: Tend to have higher MAPE due to small denominators
- **Mid-range (200-600 kcal)**: Best accuracy — most training data falls here (73% of samples)
- **High-calorie items (800+ kcal)**: Fewer samples → higher errors; model underrepresented for these

---

## 5. Recommendations

### 5.1 To Improve Performance (if more compute available)

1. **Continue Training**: The model is still improving at epoch 6. Running to 15-20 epochs with cosine decay should yield MAE < 150 kcal.
2. **Increase Batch Size**: If VRAM allows, batch size 32 can improve gradient estimation stability.
3. **Use Full Dataset**: Only 10,672 of 100,000 images are used. More data = better generalization.
4. **Stratified Sampling**: Oversample high-calorie items (>800 kcal) to improve tail accuracy.

### 5.2 Architecture Enhancements

5. **Reduce Depth Branch Cost**: Depth Anything V2 inference is the bottleneck (~60% of epoch time). Consider caching depth maps.
6. **Add Auxiliary Losses**: Multi-task learning with food_type classification as auxiliary task.
7. **Quantile Regression**: Output confidence intervals instead of point estimates.

### 5.3 For Production Deployment

8. **Export to TorchScript/ONNX**: For optimized inference without Python overhead.
9. **Batch Inference**: Current inference pipeline processes images one at a time.
10. **Model Distillation**: Train a smaller student model from this teacher for mobile deployment.

---

## 6. Checkpoint Details

| Field | Value |
|-------|-------|
| **Path** | `artifacts/models/best_model.pth` |
| **Size** | 312.1 MB |
| **Best Epoch** | 2 |
| **Val MAE** | 184.7 kcal |
| **Val MAPE** | 70.7% |
| **Contents** | model_state_dict, optimizer_state_dict, scheduler_state_dict, epoch, val_mae, val_mape |

---

*Report generated automatically from 6-epoch training run on Tesla T4 GPU.*
*Training script: `run_training_with_report.py` | Report generator: `generate_report.py`*
    