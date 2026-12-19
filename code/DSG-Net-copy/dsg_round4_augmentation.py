"""Preserve pixels while exchanging the scanning orientations during training."""
import torch
from PIL import Image


class RandomQuarterTurn:
    def __init__(self, probability):
        self.probability = probability

    def __call__(self, image):
        if torch.rand(()) < self.probability:
            choice = torch.randint(2, ()).item()
            operation = (Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_270)[choice]
            return image.transpose(operation)
        return image
