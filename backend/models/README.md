# Model weights

Place the trained EfficientNet-B0 checkpoint here after running:

```powershell
python scripts/train_image_model.py --data-dir data/image_dataset --epochs 5
```

The default output is `models/deeptrace_image_efficientnet_b0.pt`.
Do not commit large or private datasets. Configure the runtime path using
`DEEPTRACE_IMAGE_MODEL_PATH`. No trained weights are included in this repository.
