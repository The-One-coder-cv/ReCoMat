# Training initialization checkpoint

The ReCoMat-S training configuration initializes the model from a ViTMatte-S
checkpoint.

Before training, place the initialization checkpoint at:

```text
pretrained/ViTMatte_S_Com_with_teacher.pth
```

This initialization checkpoint is required for the provided training configuration.
It is not required for inference when using a trained ReCoMat checkpoint.
