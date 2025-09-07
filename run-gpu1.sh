### wandb
# --wandb --project tta-defense-target 

# indiscriminate
CUDA_VISIBLE_DEVICES=1 python3 main.py --cfg ./cfgs/tent.yaml \

# # target 
# CUDA_VISIBLE_DEVICES=0 python test_attack.py --cfg ./cfgs/cifar10/tent.yaml \
# ATTACK.TARGETED True \
# MODEL.ARCH resnet26 MODEL.NORM med ATTACK.STEPS 100 ATTACK.SOURCE 40