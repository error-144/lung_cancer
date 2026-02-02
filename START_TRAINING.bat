@echo off
echo ======================================================================
echo LUNG DISEASE CLASSIFICATION - TRAINING STARTER
echo ======================================================================
echo.
echo This will start training your Prototype-CNN model on Top 8 diseases
echo.
echo Model: EfficientNet-B4 + CBAM + Prototypes + Evidential Uncertainty
echo Dataset: Top 8 diseases (2,104 training samples)
echo Expected Time: 8-15 hours for 50 epochs
echo.
echo ======================================================================
echo.

choice /C YN /M "Start FULL training (50 epochs)"
if errorlevel 2 goto TEST
if errorlevel 1 goto FULL

:FULL
echo.
echo Starting FULL training (50 epochs)...
echo Progress will be shown below
echo You can monitor in TensorBoard: tensorboard --logdir logs_top8
echo.
python src/train_with_config.py --config configs/top8_base.yaml
goto END

:TEST
echo.
choice /C YN /M "Start QUICK TEST (1 epoch)"
if errorlevel 2 goto CANCEL
if errorlevel 1 goto QUICKTEST

:QUICKTEST
echo.
echo Starting QUICK TEST (1 epoch)...
echo This will verify everything works before full training
echo.
python src/train_with_config.py --config configs/quick_test.yaml
goto END

:CANCEL
echo.
echo Training cancelled.
goto END

:END
echo.
echo ======================================================================
echo Training session ended
echo ======================================================================
pause
