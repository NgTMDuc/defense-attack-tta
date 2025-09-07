from copy import deepcopy

import torch
import torch.nn as nn
import torch.jit
import numpy as np
import matplotlib.pyplot as plt
import random

from pdb import set_trace as st
from src.models.norm import *
from src.methods.transformations import apply_random_aug
class Tent(nn.Module):
    """Tent adapts a model by entropy minimization during testing.

    Once tented, a model adapts itself by updating on every forward.
    """
    def __init__(self, model, optimizer, steps=1, episodic=False, defense_strategy="none"):
        super().__init__()
        self.model = model
        self.optimizer = optimizer
        self.steps = steps
        assert steps > 0, "tent requires >= 1 step(s) to forward and update"
        self.episodic = episodic
        self.defense_strategy = defense_strategy
        # note: if the model is never reset, like for continual adaptation,
        # then skipping the state copy would save memory
        self.model_state, self.optimizer_state = \
            copy_model_and_optimizer(self.model, self.optimizer)

    def forward(self, x, intermediate = False, adapt = True):
        if not adapt:
            return self.model(x, intermediate)
        if self.episodic:
            self.reset()

        for _ in range(self.steps):
            if intermediate:
                features, outputs = forward_and_adapt(x, self.model, self.optimizer, intermediate, self.defense_strategy)
            else:
                outputs = forward_and_adapt(x, self.model, self.optimizer, intermediate, self.defense_strategy)
        
        if intermediate:
            return features, outputs
        return outputs

    def reset(self):
        if self.model_state is None or self.optimizer_state is None:
            raise Exception("cannot reset without saved model/optimizer state")
        load_model_and_optimizer(self.model, self.optimizer, self.model_state, self.optimizer_state)

    @staticmethod
    def configure_model(cfg, model):
        """Configure model for use with tent."""
        # train mode, because tent optimizes the model to minimize entropy
        model.train()
        # disable grad, to (re-)enable only what tent updates
        model.requires_grad_(False)
        # configure norm for tent updates: enable grad + force batch statisics
        for m in model.modules():
            if isinstance(m, (RobustBN1d, RobustBN2d, RobustMedBN2d, RobustMMBN2d)):
                m.requires_grad_(True)
                m.training = True
            elif isinstance(
                m,
                (nn.BatchNorm2d, BatchNorm, MedNorm, MMNorm, MsMNorm, MoMNorm),
            ):
                m.requires_grad_(True)
                if cfg.MODEL.ADAPTATION != "RBN":
                    m.track_running_stats = False
                    m.running_mean = None
                    m.running_var = None
            elif isinstance(m, (nn.LayerNorm, nn.GroupNorm)):
                m.requires_grad_(True)

        return model

    @staticmethod
    def collect_params(model):
        """Collect the affine scale + shift parameters from batch norms.

        Walk the model's modules and collect all batch normalization parameters.
        Return the parameters and their names.

        Note: other choices of parameterization are possible!
        """
        params = []
        names = []
        for nm, m in model.named_modules():
            if isinstance(
                m,
                (
                    nn.BatchNorm2d,
                    nn.GroupNorm,
                    RobustBN1d,
                    RobustBN2d,
                    RobustMedBN2d,
                    RobustMMBN2d,
                ),
            ):
                for np, p in m.named_parameters():
                    if np in ["weight", "bias"]:  # weight is scale, bias is shift
                        params.append(p)
                        names.append(f"{nm}.{np}")
        return params, names

    def _new_optimizer_like(self, new_params):
        """
        Khởi tạo optimizer mới có *cùng class* và *cùng cấu hình param groups*
        như optimizer gốc, nhưng áp vào `new_params` (của model đã deepcopy).
        """
        import copy
        OldOptCls = type(self.optimizer)

        # 1) Tính chiều dài mỗi group ở optimizer gốc để chia lại new_params cho khớp
        group_lens = [len(g["params"]) for g in self.optimizer.param_groups]
        assert sum(group_lens) == sum(len(g["params"]) for g in self.optimizer.param_groups), "param counting failed"
        assert sum(group_lens) == len([p for g in self.optimizer.param_groups for p in g["params"]]), "flatten mismatch"

        # 2) Cắt new_params theo đúng cấu trúc group_lens
        new_param_groups = []
        idx = 0
        for g in self.optimizer.param_groups:
            n = len(g["params"])
            slice_params = new_params[idx: idx + n]
            idx += n
            # sao chép mọi option trừ 'params'
            g_opts = {k: copy.deepcopy(v) for k, v in g.items() if k != "params"}
            new_param_groups.append({"params": slice_params, **g_opts})

        # 3) Tạo optimizer mới từ class cũ với các group mới
        new_optimizer = OldOptCls(new_param_groups, **getattr(self.optimizer, "defaults", {}))

        return new_optimizer


    def full_copy(self, snapshot: str = "now"):
        """
        Tạo một bản sao *độc lập hoàn toàn* của Tent (model + optimizer + snapshots).
        snapshot: "now" (mặc định, reset về thời điểm clone) hoặc "orig" (reset về snapshot gốc của bản gốc).
        """
        from copy import deepcopy as _dc

        # 1) deepcopy model hiện tại
        new_model = _dc(self.model)
        # giữ nguyên mode hiện tại của Tent: Tent.configure_model đã được gọi từ ngoài trước đó
        # nếu muốn đảm bảo, bạn có thể gọi lại configure_model ở đây (cần cfg), nhưng Tent hiện tại không giữ cfg.

        # 2) thu thập params theo đúng logic của Tent
        new_params, _ = Tent.collect_params(new_model)

        # 3) rebuild optimizer cùng cấu hình param groups như bản gốc
        new_optimizer = self._new_optimizer_like(new_params)

        # 4) nạp đầy đủ state của optimizer gốc (buffers, momentum…)
        new_optimizer.load_state_dict(_dc(self.optimizer.state_dict()))

        # 5) tạo instance Tent mới mà không gọi __init__
        clone = Tent.__new__(Tent)
        nn.Module.__init__(clone)

        # 6) gán thuộc tính
        clone.model = new_model
        clone.optimizer = new_optimizer
        clone.steps = self.steps
        clone.episodic = self.episodic
        clone.defense_strategy = self.defense_strategy
        # 7) snapshot cho reset()
        if snapshot == "now":
            clone.model_state, clone.optimizer_state = copy_model_and_optimizer(clone.model, clone.optimizer)
        elif snapshot == "orig":
            clone.model_state = _dc(self.model_state)
            clone.optimizer_state = _dc(self.optimizer_state)
        else:
            raise ValueError("snapshot must be 'now' or 'orig'")

        return clone

@torch.jit.script
def softmax_entropy(x: torch.Tensor) -> torch.Tensor:
    """Entropy of softmax distribution from logits."""
    return -(x.softmax(1) * x.log_softmax(1)).sum(1)


@torch.enable_grad()  # ensure grads in possible no grad context for testing
def forward_and_adapt(x, model, optimizer, intermediate = False, defense_strategy = None):
    """Forward and adapt model on batch of data.

    Measure entropy of the model prediction, take gradients, and update params.
    """
    optimizer.zero_grad()
    # forward
    if intermediate:
        features, outputs = model(x, intermediate)
    else:
        outputs = model(x, intermediate)
    # adapt
    entropy = softmax_entropy(outputs)  # shape [B]

    # Defense: KL-based reweight using augmentation
    if defense_strategy == "kl_aug":
        x_aug = apply_random_aug(x)
        with torch.no_grad():
            outputs_aug = model(x_aug, intermediate) if intermediate else model(x_aug, intermediate)

        p = outputs.softmax(1)
        q = outputs_aug.softmax(1)
        kl_div = (p * (p.log() - q.log())).sum(1)  # shape [B]

        # Normalize KL weights to [0, 1]
        w = (kl_div - kl_div.min()) / (kl_div.max() - kl_div.min() + 1e-8)
        loss = (entropy * w).mean()
    else:
        loss = entropy.mean()

    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    if intermediate:
        return features, outputs
    else:
        return outputs


def copy_model_and_optimizer(model, optimizer):
    """Copy the model and optimizer states for resetting after adaptation."""
    model_state = deepcopy(model.state_dict())
    optimizer_state = deepcopy(optimizer.state_dict())
    return model_state, optimizer_state


def load_model_and_optimizer(model, optimizer, model_state, optimizer_state):
    """Restore the model and optimizer states from copies."""
    model.load_state_dict(model_state, strict=True)
    optimizer.load_state_dict(optimizer_state)


def configure_model_eval(model):
    """Configure model for use with tent."""
    # train mode, because tent optimizes the model to minimize entropy
    model.eval()
    # disable grad, to (re-)enable only what tent updates
    model.requires_grad_(False)
    # configure norm for tent updates: enable grad + force batch statisics
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.requires_grad_(True)
            # force use of batch stats in train and eval modes
    return model


def check_model(model):
    """Check model for compatability with tent."""
    is_training = model.training
    assert is_training, "tent needs train mode: call model.train()"
    param_grads = [p.requires_grad for p in model.parameters()]
    has_any_params = any(param_grads)
    has_all_params = all(param_grads)
    assert has_any_params, "tent needs params to update: " "check which require grad"
    assert not has_all_params, (
        "tent should not update all params: " "check which require grad"
    )
    has_bn = any([isinstance(m, nn.BatchNorm2d) for m in model.modules()])
    assert has_bn, "tent needs normalization for its optimization"
