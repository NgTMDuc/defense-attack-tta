import random
import torchvision.transforms as T
from torchvision.transforms import InterpolationMode
import torch
from src.defense.defense import get_defense, DefenseType
# Define a pool of transforms (all are weak-to-moderate strength)
AUGMENT_POOL = [
    T.RandomHorizontalFlip(p=1.0),
    T.RandomVerticalFlip(p=1.0),
    T.RandomRotation(degrees=15),
    T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
    T.RandomAffine(degrees=0, translate=(0.1, 0.1)),  # giữ kích thước
    T.GaussianBlur(kernel_size=3),
    T.RandomPerspective(distortion_scale=0.2, p=1.0),
]

def _get_all_defenses():
    """Chỉ lấy các defense: jpeg và quantize."""
    defenses = []
    for name in (DefenseType.JPEG.value, DefenseType.QUANTIZATION.value):
        defense = get_defense(str(name), None)
        if defense is not None:
            defenses.append(defense)
    return defenses


def apply_random_aug(x_batch):
    """Áp dụng ngẫu nhiên augmentation hoặc defense lên từng ảnh.

    Hỗ trợ torchvision transforms (PIL→PIL) và defense từ get_defense (tensor→tensor).
    """
    x_aug_list = []
    to_pil = T.ToPILImage()
    to_tensor = T.ToTensor()

    combined_pool = list(AUGMENT_POOL) + _get_all_defenses()

    for img in x_batch:
        op = random.choice(combined_pool)
        # Nếu là Defense (callable trả về tensor), áp dụng trực tiếp trên tensor
        if hasattr(op, "get_name") and callable(op):
            img_aug = op(img)
            # Đảm bảo cùng device như ảnh gốc
            img_aug = img_aug.to(img.device)
        else:
            # Mặc định coi là torchvision transform: dùng đường PIL -> Tensor
            img_pil = to_pil(img.cpu())
            img_aug_pil = op(img_pil)
            img_aug = to_tensor(img_aug_pil).to(img.device)

        x_aug_list.append(img_aug)

    return torch.stack(x_aug_list)
