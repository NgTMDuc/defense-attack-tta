import os
import timm
from torchvision.models import resnet50, ResNet50_Weights, convnext_base, ConvNeXt_Base_Weights, efficientnet_b0, EfficientNet_B0_Weights
from src.models import *
import torch
from src.models.norm import *

def get_named_submodule(model, sub_name:str):
    names = sub_name.split(".")
    module = model
    for name in names:
        module = getattr(module, name)
    
    return module

def set_named_submodule(model, sub_name, value):
    names = sub_name.split(".")
    module = model
    for i in range(len(names)):
        if i != len(names) -1:
            module = getattr(module, names[i])
        else:
            setattr(module, names[i], value)
def custom_norm(
        model, cfg
):
    if cfg.MODEL.ADAPTATION == "sotta" or cfg.TEST.EMA:
        normlayer_names = []
        for name, sub_module in model.named_modules():
            if isinstance(sub_module, nn.BatchNorm1d) or isinstance(sub_module, nn.BatchNorm2d):
                normlayer_names.append(name)
        
        for name in normlayer_names:
            bn_layer = get_named_submodule(model, name)
            if isinstance(bn_layer, nn.BatchNorm1d):
                NewBN = RobustBN1d
            elif isinstance(bn_layer, nn.BatchNorm2d):
                if cfg.MODEL.NORM == "bn":
                    NewBN = RobustBN2d
                elif cfg.MODEL.NORM == "med":
                    NewBN = RobustMedBN2d
                elif cfg.MODEL.NORM == "mm":
                    NewBN = RobustMMBN2d
                else:
                    raise RuntimeError()
            momentum_bn = NewBN(bn_layer, cfg.TEST.BN_MOMENTUM)
            momentum_bn.requires_grad_(True)
            set_named_submodule(model, name, momentum_bn)
    else:
        normlayer_names = []
        for name, sub_module in model.named_modules():
            if isinstance(sub_module, nn.BatchNorm1d) or isinstance(sub_module, nn.BatchNorm2d):
                normlayer_names.append(name)
        print(normlayer_names)
        for name in normlayer_names:
            bn_layer = get_named_submodule(model, name)
            if isinstance(bn_layer, nn.BatchNorm1d):
                NewBN = RobustBN1d
            elif isinstance(bn_layer, nn.BatchNorm2d):
                if cfg.MODEL.NORM == "bn":
                    NewBN = BatchNorm
                elif cfg.MODEL.NORM == "med":
                    NewBN = MedNorm
                elif cfg.MODEL.NORM == "mm":
                    NewBN = MMNorm
            else:
                raise RuntimeError()
            momentum_bn = NewBN(bn_layer.num_features)
            momentum_bn.requires_grad_(True)
            set_named_submodule(model, name, momentum_bn)
    return model

def load_model(model_name, checkpoint_dir=None, domain=None):
    if model_name == 'Hendrycks2020AugMix_ResNeXt':
        model = Hendrycks2020AugMixResNeXtNet()
        if checkpoint_dir is not None:
            checkpoint_path = os.path.join(checkpoint_dir, 'Hendrycks2020AugMix_ResNeXt.pt')
            if not os.path.exists(checkpoint_path):
                raise ValueError('No checkpoint found at {}'.format(checkpoint_path))
            model.load_state_dict(torch.load(checkpoint_path))
        
        else:
            raise ValueError('No checkpoint path provided')
    
    # resnet50 for imagenet
    elif model_name == "resnet50":
        model = resnet50(weights = ResNet50_Weights.IMAGENET1K_V1)
        
    elif model_name == "WideResNet":
        model = WideResNet()
        if checkpoint_dir is not None:
            checkpoint_path = os.path.join(checkpoint_dir, 'WideResNet.pt')
            if not os.path.exists(checkpoint_path):
                raise ValueError('No checkpoint found at {}'.format(checkpoint_path))
            model.load_state_dict(torch.load(checkpoint_path))
        else:
            raise ValueError('No checkpoint path provided')

    elif model_name == "officehome_shot":
        model = OfficeHome_Shot()
        if checkpoint_dir is not None:
            checkpoint_path = os.path.join(checkpoint_dir, "officehome", domain, "model.pt")
            if not os.path.exists(checkpoint_path):
                raise ValueError('No checkpoint found at {}'.format(checkpoint_path))
            model.load_state_dict(torch.load(checkpoint_path))
    
    elif model_name == 'domainnet126_shot':
        model= DomainNet126_Shot()
        if checkpoint_dir is not None:
            checkpoint_path = os.path.join(checkpoint_dir,'domainnet126',domain, 'model.pt')
            if not os.path.exists(checkpoint_path):
                raise ValueError('No checkpoint found at {}'.format(checkpoint_path))
            model.load_state_dict(torch.load(checkpoint_path))
    
    elif model_name == "vit":
        model=timm.create_model('vit_base_patch16_224', pretrained=True)
    
    elif model_name == 'convnext_base':
        model=convnext_base(weights=ConvNeXt_Base_Weights.DEFAULT)
        
    elif model_name == 'efficientnet_b0':
        model=efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
    
    else:
        raise ValueError('Unknown model name')

    return model