import math
import torch
from PIL import Image
from torchvision.transforms import ToPILImage, ToTensor
from io import BytesIO

from enum import Enum


class DefenseType(Enum):
    RAW = "raw"
    TVM = 'tvm'
    QUILTING = 'quilting'
    ENSEMBLE_TRAINING = 'ensemble_training'
    JPEG = 'jpeg'
    QUANTIZATION = 'quantize'

    @classmethod
    def has_value(cls, value):
        return (any(value == item.value for item in cls))

    def __str__(self):
        return str(self.value)

def _quantize_img(im, depth=8):
    assert torch.is_tensor(im)
    N = int(math.pow(2, depth))
    im = (im * N).round()
    im = im / N
    return im

def _jpeg_compression(im):
    assert torch.is_tensor(im)
    im = ToPILImage()(im)
    savepath = BytesIO()
    im.save(savepath, 'JPEG', quality=75)
    im = Image.open(savepath)
    im = ToTensor()(im)
    return im

class Defense(object):
    def __init__(self, defense, defense_name):
        assert callable(defense)
        self.defense = defense
        self.defense_name = defense_name
    
    def __call__(self, im):
        return self.defense(im)

    def get_name(self):
        return self.defense_name

def get_defense(defense_name, args):
    # Tắt in ra tên defense để tránh spam log
    
    # Handle None case
    if defense_name is None or defense_name == str(DefenseType.RAW):
        return None
    
    # Check if defense type is valid
    if not DefenseType.has_value(defense_name):
        print(f"| Defense type '{defense_name}' not defined")
        return None
    
    defense = None
    
    if defense_name == str(DefenseType.JPEG):
        def defense_func(img):
            return _jpeg_compression(img)
        defense = Defense(defense_func, defense_name)
        
    elif defense_name == str(DefenseType.QUANTIZATION):
        # Get quantization depth from args if available
        depth = 8  # default
        if hasattr(args, 'DEPTH'):
            depth = args.DEPTH
        def defense_func(img):
            return _quantize_img(img, depth=depth)
        defense = Defense(defense_func, defense_name)
        
    elif defense_name == str(DefenseType.RAW):
        # No defense - return None
        return None
        
    else:
        print(f'| No defense implementation for "{defense_name}" is available')
        return None
    
    return defense