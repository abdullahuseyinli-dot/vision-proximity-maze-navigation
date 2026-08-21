# Third-party notices

The repository's MIT License covers the original source code and documentation.
It does not replace the terms of third-party frameworks, pretrained weights, or
training datasets.

## Keras and TensorFlow

The single-frame policy uses Keras and TensorFlow. Both projects are distributed
under the Apache License 2.0; see the official
[Keras license](https://github.com/keras-team/keras/blob/master/LICENSE) and
[TensorFlow license](https://github.com/tensorflow/tensorflow/blob/master/LICENSE).
They are dependencies and their source code is not vendored in this repository.

## PyTorch and torchvision

The temporal policy uses PyTorch and torchvision. Their applicable license texts
are maintained in the official [PyTorch license](https://github.com/pytorch/pytorch/blob/main/LICENSE)
and [torchvision BSD 3-Clause license](https://github.com/pytorch/vision/blob/main/LICENSE).
These libraries are dependencies and their source code is not vendored here.

## MobileNetV3 pretrained weights

The published Keras checkpoint was initialized from Keras MobileNetV3 ImageNet
weights. The published PyTorch checkpoint was initialized from torchvision's
`MobileNet_V3_Small_Weights.IMAGENET1K_V1` weights. The checkpoint files are
included for reproducibility and remain subject to any applicable upstream
model-weight and training-data terms. The repository's MIT License does not
relicense third-party pretrained parameters or ImageNet source material.
