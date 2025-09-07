"""
Copyright to SAR Authors, ICLR 2023 Oral (notable-top-5%)
built upon on Tent code.
"""

from copy import deepcopy

import torch
import torch.nn as nn
import torch.jit
import math
import numpy as np
from src.methods.sam import SAM
from src.models.norm import *

def update_ema(ema, new_data):
    if ema is None:
        return new_data
    else:
        with torch.no_grad():
            return 0.9 * ema + (1 - 0.9) * new_data


class SAR(nn.Module):
    """SAR online adapts a model by Sharpness-Aware and Reliable entropy minimization during testing.
    Once SARed, a model adapts itself by updating on every forward.
    """
    def __init__(self, model, optimizer, lr, batch_size, num_classes, episodic=False, reset_constant=0.2, steps=1, e_margin=0.4*math.log(10000), cfg = None):
        super().__init__()
        self.cfg = cfg
        self.model, self.optimizer = model, optimizer
        self.steps = steps
        
        # assert steps > 0, "SAR requires >= 1 step(s) to forward and update"
        self.episodic = episodic

        self.margin_e0 = e_margin  # margin E_0 for reliable entropy minimization, Eqn. (2)
        self.reset_constant_em = reset_constant  # threshold e_m for model recovery scheme
        self.ema = None  # to record the moving average of model output entropy, as model recovery criteria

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
                features, outputs, ema, reset_flag = forward_and_adapt_sar(x, self.model, self.optimizer, self.margin_e0, self.reset_constant_em, self.ema, intermediate)
            else:
                # print(self.optimizer.base_optimizer)
                outputs, ema, reset_flag = forward_and_adapt_sar(x, self.model, self.optimizer, self.margin_e0, self.reset_constant_em, self.ema)
            if reset_flag:
                self.reset()
            self.ema = ema  # update moving average value of loss
        if intermediate:
            return features, outputs
        return outputs

    def reset(self):
        if self.model_state is None or self.optimizer_state is None:
            raise Exception("cannot reset without saved model/optimizer state")
        load_model_and_optimizer(self.model, self.optimizer,
                                 self.model_state, self.optimizer_state)
        self.ema = None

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
    
    def _detect_freeze_top(self, model_for_probe):
        """
        Suy đoán freeze_top bằng cách khớp số lượng tham số mà optimizer gốc đang quản lý.
        Trả về True/False nếu suy ra được, hoặc None nếu mơ hồ.
        """
        # Số tham số trong optimizer gốc
        orig_nparams = sum(len(g["params"]) for g in self.optimizer.param_groups)

        # Thử với freeze_top=False
        params_F, _ = SAR.collect_params(model_for_probe, freeze_top=False)
        nF = len(params_F)

        # Thử với freeze_top=True
        params_T, _ = SAR.collect_params(model_for_probe, freeze_top=True)
        nT = len(params_T)

        match_F = (nF == orig_nparams)
        match_T = (nT == orig_nparams)

        if match_F and not match_T:
            return False
        if match_T and not match_F:
            return True
        # mơ hồ hoặc không khớp cái nào
        return None


    def full_clone(self, snapshot: str = "now", freeze_top: bool | None = None):
        """
        Clone *độc lập hoàn toàn* SAR (model + SAM optimizer + EMA + cfg + snapshots).
        - Nếu freeze_top=None: tự động dò theo optimizer gốc.
        Có thể ép cứng bằng freeze_top=True/False.
        - snapshot: "now" (mặc định, reset về thời điểm clone) hoặc "orig" (reset về snapshot gốc của bản gốc).
        """
        from copy import deepcopy as _dc
        import torch

        # 1) deepcopy model hiện tại và (re)configure theo cfg
        new_model = _dc(self.model)
        new_model = SAR.configure_model(self.cfg, new_model)

        # 2) Nếu chưa chỉ định freeze_top, tự phát hiện
        if freeze_top is None:
            inferred = self._detect_freeze_top(new_model)
            if inferred is None:
                raise RuntimeError(
                    "Không suy ra được freeze_top tự động. "
                    "Hãy gọi full_clone(..., freeze_top=True/False) một cách tường minh."
                )
            freeze_top = inferred

        # 3) Thu thập params theo đúng chính sách freeze_top
        new_params, _ = SAR.collect_params(new_model, freeze_top=freeze_top)

        # Sanity check: số lượng param nhóm mới khớp với optimizer gốc?
        orig_nparams = sum(len(g["params"]) for g in self.optimizer.param_groups)
        if len(new_params) != orig_nparams:
            raise RuntimeError(
                f"Số params không khớp giữa clone ({len(new_params)}) và gốc ({orig_nparams}). "
                f"Hãy kiểm tra collect_params / freeze_top."
            )

        # 4) Lấy hyperparams SGD từ optimizer gốc
        pg0 = self.optimizer.param_groups[0]
        sgd_kwargs = {
            "lr": pg0.get("lr", 1e-3),
            "momentum": pg0.get("momentum", 0.9),
            "weight_decay": pg0.get("weight_decay", 0.0),
            "nesterov": pg0.get("nesterov", False),
        }

        # 5) Lấy hyperparams riêng của SAM (rho/adaptive; thêm key nếu SAM của bạn có)
        sam_kwargs = {}
        for k in ("rho", "adaptive"):
            # Với SAM bạn đưa, những key này nằm trong group defaults/param_group
            if k in pg0:
                sam_kwargs[k] = pg0[k]
            elif hasattr(self.optimizer, k):
                sam_kwargs[k] = getattr(self.optimizer, k)

        # 6) Suy ra lớp base optimizer từ SAM gốc
        base_inst = getattr(self.optimizer, "base_optimizer", None)
        base_cls = type(base_inst) if isinstance(base_inst, torch.optim.Optimizer) else torch.optim.SGD

        # 7) Khởi tạo SAM mới với config giống hệt
        new_optimizer = SAM(new_params, base_cls, **sam_kwargs, **sgd_kwargs)

        # 8) Nạp đầy đủ state từ optimizer gốc (momentum buffers, v.v.)
        new_optimizer.load_state_dict(_dc(self.optimizer.state_dict()))

        # 9) Kiểm tra khớp số group/params (bảo vệ runtime)
        assert len(new_optimizer.param_groups) == len(self.optimizer.param_groups), "param_groups mismatch"
        for g_new, g_old in zip(new_optimizer.param_groups, self.optimizer.param_groups):
            assert len(g_new["params"]) == len(g_old["params"]), "param count mismatch in a group"

        # 10) Tạo instance SAR mới mà không gọi __init__
        clone = SAR.__new__(SAR)
        nn.Module.__init__(clone)

        # 11) Gán fields
        clone.cfg = self.cfg
        clone.model = new_model
        clone.optimizer = new_optimizer
        clone.steps = self.steps
        clone.episodic = self.episodic
        clone.margin_e0 = self.margin_e0
        clone.reset_constant_em = self.reset_constant_em
        clone.ema = _dc(self.ema)

        # 12) Snapshot cho reset()
        if snapshot == "now":
            clone.model_state, clone.optimizer_state = copy_model_and_optimizer(clone.model, clone.optimizer)
        elif snapshot == "orig":
            clone.model_state = _dc(self.model_state)
            clone.optimizer_state = _dc(self.optimizer_state)
        else:
            raise ValueError("snapshot must be 'now' or 'orig'")

        # (tuỳ chọn) lưu cờ freeze_top để bạn tra cứu sau này
        clone._freeze_top = freeze_top

        return clone


    # @staticmethod
    def prepare_SAR_model_and_optimizer(self, model, lr, batch_size):
        model = SAR.configure_model(self.cfg, model)
        params, param_names = SAR.collect_params(model)
        base_optimizer = torch.optim.SGD
        if batch_size == 1:
            lr = 2 * lr
        optimizer = SAM(params, base_optimizer, lr=lr, momentum=0.9)
        return model, optimizer

    @staticmethod
    def collect_params(model, freeze_top=False):
        """Collect the affine scale + shift parameters from norm layers.
        Walk the model's modules and collect all normalization parameters.
        Return the parameters and their names.
        Note: other choices of parameterization are possible!
        """
        params = []
        names = []
        for nm, m in model.named_modules():
            # skip top layers for adaptation: layer4 for ResNets and blocks9-11 for Vit-Base
            if freeze_top:
                if "layer4" in nm:
                    continue
                if "blocks.9" in nm:
                    continue
                if "blocks.10" in nm:
                    continue
                if "blocks.11" in nm:
                    continue
                if "norm." in nm:
                    continue
                if nm in ["norm"]:
                    continue

            if isinstance(
                m,
                (
                    nn.BatchNorm2d,
                    nn.LayerNorm,
                    nn.GroupNorm,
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

@torch.jit.script
def softmax_entropy(x: torch.Tensor) -> torch.Tensor:
    """Entropy of softmax distribution from logits."""
    return -(x.softmax(1) * x.log_softmax(1)).sum(1)


@torch.enable_grad()  # ensure grads in possible no grad context for testing
def forward_and_adapt_sar(x, model, optimizer, margin, reset_constant, ema, intermediate = False):
    """Forward and adapt model input data.
    Measure entropy of the model prediction, take gradients, and update params.
    """
    optimizer.zero_grad()
    if intermediate:
        features, outputs = model(x, intermediate)
    # forward
    else:
        outputs = model(x)
    # adapt
    # filtering reliable samples/gradients for further adaptation; first time forward
    entropys = softmax_entropy(outputs)
    filter_ids_1 = torch.where(entropys < margin)
    entropys = entropys[filter_ids_1]
    loss = entropys.mean(0)
    loss.backward()

    optimizer.first_step(zero_grad=True) # compute \hat{\epsilon(\Theta)} for first order approximation, Eqn. (4)
    entropys2 = softmax_entropy(model(x))
    entropys2 = entropys2[filter_ids_1]  # second time forward  
    loss_second_value = entropys2.clone().detach().mean(0)
    filter_ids_2 = torch.where(entropys2 < margin)  # here filtering reliable samples again, since model weights have been changed to \Theta+\hat{\epsilon(\Theta)}
    loss_second = entropys2[filter_ids_2].mean(0)
    if not np.isnan(loss_second.item()):
        ema = update_ema(ema, loss_second.item())  # record moving average loss values for model recovery

    # second time backward, update model weights using gradients at \Theta+\hat{\epsilon(\Theta)}
    loss_second.backward()
    optimizer.second_step(zero_grad=True)

    # perform model recovery
    reset_flag = False
    if ema is not None:
        if ema < reset_constant:
            print(f"ema < reset_constant: {reset_constant}, now reset the model")
            reset_flag = True
    if intermediate:
        return features, outputs, ema, reset_flag
    return outputs, ema, reset_flag


def copy_model_and_optimizer(model, optimizer):
    """Copy the model and optimizer states for resetting after adaptation."""
    model_state = deepcopy(model.state_dict())
    optimizer_state = deepcopy(optimizer.state_dict())
    return model_state, optimizer_state


def load_model_and_optimizer(model, optimizer, model_state, optimizer_state):
    """Restore the model and optimizer states from copies."""
    model.load_state_dict(model_state, strict=True)
    optimizer.load_state_dict(optimizer_state)

def check_model(model):
    """Check model for compatability with SAR."""
    is_training = model.training
    assert is_training, "SAR needs train mode: call model.train()"
    param_grads = [p.requires_grad for p in model.parameters()]
    has_any_params = any(param_grads)
    has_all_params = all(param_grads)
    assert has_any_params, "SAR needs params to update: " \
                           "check which require grad"
    assert not has_all_params, "SAR should not update all params: " \
                               "check which require grad"
    has_norm = any([isinstance(m, (nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)) for m in model.modules()])
    assert has_norm, "SAR needs normalization layer parameters for its optimization"

