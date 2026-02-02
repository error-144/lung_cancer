@echo off
echo ============================================================
echo Lung Disease Classification - Top 5 Training Setup
echo ============================================================
echo.

echo Step 1: Preparing Top 5 dataset with FULL "No Finding" data...
echo This will:
echo   - Select Top 5 classes
echo   - Use ALL "No Finding" samples (60,361 - no limit!)
echo   - Create dataset with ~97,798 total samples
echo   - Split by patient ID (70%% train, 15%% val, 15%% test)
echo.

python src/prepare_full_dataset.py --mode full --output-dir data_top5_full

if errorlevel 1 (
    echo.
    echo ERROR: Dataset preparation failed!
    pause
    exit /b 1
)

echo.
echo ============================================================
echo Step 2: Starting training with Top 5 configuration...
echo ============================================================
echo.
echo Training Parameters:
echo   - Classes: 5 (No Finding, Infiltration, Atelectasis, Effusion, Consolidation)
echo   - Dataset: 97,798 images (68K train, 15K val, 15K test)
echo   - Epochs: 15 (optimized to stop before overfitting)
echo   - Batch Size: 16
echo   - Learning Rate: 1e-4 (matches successful 60%% run)
echo   - Model: EfficientNet-B4 with Prototype CNN
echo   - Loss: Focal Loss (gamma=2.0) - handles class imbalance
echo   - Regularization: dropout 0.5, weight decay 0.01
echo.
echo Training will run for 15 epochs (~6-7 hours). Press Ctrl+C to stop manually.
echo.

python src/train_with_config.py --config configs/full_top5.yaml

if errorlevel 1 (
    echo.
    echo ERROR: Training failed!
    pause
    exit /b 1
)

echo.
echo ============================================================
echo Training Complete!
echo ============================================================
echo.
echo Results saved to:
echo   - Checkpoints: checkpoints_top5_full_nofinding/
echo   - Logs: logs_top5_full_nofinding/
echo.
echo To view training progress:
echo   tensorboard --logdir logs_top5_full_nofinding
echo.
pause

