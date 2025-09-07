import math
from copy import deepcopy

import torch
import torch.jit
import torch.nn as nn
import torch.nn.functional as F
from src.models.norm import *
from src.methods.transformations import apply_random_aug

class EATA(nn.Module):
    def __init__(self, 
                 model, 
                 optimizer, 
                 fishers=None, 
                 fisher_alpha=2000.0, 
                 steps=1, 
                 episodic=False,
                 e_margin=math.log(1000) / 2 - 1, 
                 d_margin=0.05,
                 defense_strategy: str = "none"):
        super().__init__()
        self.model = model
        self.optimizer = optimizer
        self.steps = steps

        assert steps > 0, "EATA requires >= 1 step(s) to forward and update"

        self.episodic = episodic

        self.num_samples_update_1 = 0  # number of samples after First filtering, exclude unreliable samples
        self.num_samples_update_2 = 0  # number of samples after Second filtering, exclude both unreliable and redundant samples
        self.e_margin = e_margin  # hyper-parameter E_0 (Eqn. 3)
        self.d_margin = d_margin  # hyper-parameter \epsilon for consine simlarity thresholding (Eqn. 5)

        self.current_model_probs = None  # the moving average of probability vector (Eqn. 4)

        self.fishers = fishers  # fisher regularizer items for anti-forgetting, need to be calculated pre model adaptation (Eqn. 9)
        self.fisher_alpha = fisher_alpha  # trade-off \beta for two losses (Eqn. 8)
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
        if self.steps > 0:
            for _ in range(self.steps):
                if intermediate:
                    features,  outputs, num_counts_2, num_counts_1, updated_probs = forward_and_adapt_eata(x, self.model,
                                                                                                self.optimizer,
                                                                                                self.fishers, self.e_margin,
                                                                                                self.current_model_probs,
                                                                                                fisher_alpha=self.fisher_alpha,
                                                                                                num_samples_update=self.num_samples_update_2,
                                                                                                d_margin=self.d_margin,
                                                                                                intermediate = intermediate,
                                                                                                defense_strategy=self.defense_strategy)
                else:
                    outputs, num_counts_2, num_counts_1, updated_probs = forward_and_adapt_eata(x, self.model,
                                                                                                self.optimizer,
                                                                                                self.fishers, self.e_margin,
                                                                                                self.current_model_probs,
                                                                                                fisher_alpha=self.fisher_alpha,
                                                                                                num_samples_update=self.num_samples_update_2,
                                                                                                d_margin=self.d_margin,
                                                                                                defense_strategy=self.defense_strategy)
                self.num_samples_update_2 += num_counts_2
                self.num_samples_update_1 += num_counts_1
                self.reset_model_probs(updated_probs)
        else:
            self.model.eval()
            with torch.no_grad():
                outputs = self.model(x)
        
        if intermediate:
            return features, outputs
        return outputs
    
    def reset(self):
        if self.model_state is None or self.optimizer_state is None:
            raise Exception("cannot reset without saved model/optimizer state")
        load_model_and_optimizer(self.model, self.optimizer,
                                 self.model_state, self.optimizer_state)

    def reset_steps(self, new_steps):
        self.steps = new_steps

    def reset_model_probs(self, probs):
        self.current_model_probs = probs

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
        Tạo optimizer mới cùng class và cấu hình param groups với optimizer gốc,
        nhưng áp vào danh sách `new_params` (đã thu thập từ model deepcopy).
        """
        import copy
        OldOptCls = type(self.optimizer)

        # cấu trúc group theo optimizer gốc
        group_lens = [len(g["params"]) for g in self.optimizer.param_groups]
        new_param_groups = []
        idx = 0
        for g in self.optimizer.param_groups:
            n = len(g["params"])
            slice_params = new_params[idx: idx + n]
            idx += n
            g_opts = {k: copy.deepcopy(v) for k, v in g.items() if k != "params"}
            new_param_groups.append({"params": slice_params, **g_opts})

        new_optimizer = OldOptCls(new_param_groups, **getattr(self.optimizer, "defaults", {}))
        return new_optimizer

    def full_copy(self, snapshot: str = "now"):
        """
        Tạo một bản sao độc lập hoàn toàn của EATA (model + optimizer + snapshots).
        snapshot: "now" (mặc định) hoặc "orig" (dùng snapshot gốc của bản gốc).
        """
        from copy import deepcopy as _dc

        # deepcopy model hiện tại
        new_model = _dc(self.model)

        # thu thập params theo logic EATA
        new_params, _ = EATA.collect_params(new_model)

        # rebuild optimizer theo cấu trúc như bản gốc và nạp state
        new_optimizer = self._new_optimizer_like(new_params)
        new_optimizer.load_state_dict(_dc(self.optimizer.state_dict()))

        # tạo instance EATA mới mà không gọi __init__
        clone = EATA.__new__(EATA)
        nn.Module.__init__(clone)

        # gán thuộc tính
        clone.model = new_model
        clone.optimizer = new_optimizer
        clone.steps = self.steps
        clone.episodic = self.episodic
        clone.num_samples_update_1 = self.num_samples_update_1
        clone.num_samples_update_2 = self.num_samples_update_2
        clone.e_margin = self.e_margin
        clone.d_margin = self.d_margin
        clone.current_model_probs = _dc(self.current_model_probs)
        clone.fishers = _dc(self.fishers)
        clone.fisher_alpha = self.fisher_alpha
        clone.defense_strategy = self.defense_strategy

        # snapshots cho reset()
        if snapshot == "now":
            clone.model_state, clone.optimizer_state = copy_model_and_optimizer(clone.model, clone.optimizer)
        elif snapshot == "orig":
            clone.model_state = _dc(self.model_state)
            clone.optimizer_state = _dc(self.optimizer_state)
        else:
            raise ValueError("snapshot must be 'now' or 'orig'")

        return clone

    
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
    """Check model for compatability with eata."""
    is_training = model.training
    assert is_training, "eata needs train mode: call model.train()"
    param_grads = [p.requires_grad for p in model.parameters()]
    has_any_params = any(param_grads)
    has_all_params = all(param_grads)
    assert has_any_params, "eata needs params to update: " \
                           "check which require grad"
    assert not has_all_params, "eata should not update all params: " \
                               "check which require grad"
    has_bn = any([isinstance(m, nn.BatchNorm2d) for m in model.modules()])
    assert has_bn, "eata needs normalization for its optimization"

def update_model_probs(current_model_probs, new_probs):
    if current_model_probs is None:
        if new_probs.size(0) == 0:
            return None
        else:
            with torch.no_grad():
                return new_probs.mean(0)
    else:
        if new_probs.size(0) == 0:
            with torch.no_grad():
                return current_model_probs
        else:
            with torch.no_grad():
                return 0.9 * current_model_probs + (1 - 0.9) * new_probs.mean(0)

@torch.jit.script
def softmax_entropy(x: torch.Tensor) -> torch.Tensor:
    """Entropy of softmax distribution from logits."""
    temprature = 1
    x = x / temprature
    x = -(x.softmax(1) * x.log_softmax(1)).sum(1)
    return x


@torch.enable_grad()  # ensure grads in possible no grad context for testing
def forward_and_adapt_eata(x, model, optimizer, fishers, e_margin, current_model_probs, fisher_alpha=50.0,
                           d_margin=0.05, scale_factor=2, num_samples_update=0, intermediate = False,
                           defense_strategy: str = "none"):
    """Forward and adapt model on batch of data.
    Measure entropy of the model prediction, take gradients, and update params.
    Return: 
    1. model outputs; 
    2. the number of reliable and non-redundant samples; 
    3. the number of reliable samples;
    4. the moving average  probability vector over all previous samples
    """
    # forward
    if intermediate:
        features, outputs = model(x, intermediate)
    else:
        outputs = model(x, intermediate)
    outputs = model(x)
    # adapt
    entropys = softmax_entropy(outputs)
    # filter unreliable samples
    filter_ids_1 = torch.where(entropys < e_margin)
    ids1 = filter_ids_1
    ids2 = torch.where(ids1[0] > -0.1)
    entropys = entropys[filter_ids_1]
    # filter redundant samples
    if current_model_probs is not None:
        cosine_similarities = F.cosine_similarity(current_model_probs.unsqueeze(dim=0),
                                                  outputs[filter_ids_1].softmax(1), dim=1)
        filter_ids_2 = torch.where(torch.abs(cosine_similarities) < d_margin)
        entropys = entropys[filter_ids_2]
        ids2 = filter_ids_2
        updated_probs = update_model_probs(current_model_probs, outputs[filter_ids_1][filter_ids_2].softmax(1))
    else:
        updated_probs = update_model_probs(current_model_probs, outputs[filter_ids_1].softmax(1))
    coeff = 1 / (torch.exp(entropys.clone().detach() - e_margin))
    # implementation version 1, compute loss, all samples backward (some unselected are masked)
    entropys = entropys.mul(coeff)  # reweight entropy losses for diff. samples

    # Optional KL-based reweight similar to Tent
    if defense_strategy == "kl_aug":
        with torch.no_grad():
            x_aug = apply_random_aug(x)
            outputs_aug = model(x_aug)
        # use the same filtered ids
        p = outputs[filter_ids_1].softmax(1)
        if p.numel() > 0:
            q = outputs_aug[filter_ids_1].softmax(1)
            kl_div = (p * (p.log() - q.log())).sum(1)
            # if second filtering applied
            if current_model_probs is not None:
                kl_div = kl_div[filter_ids_2]
            if kl_div.numel() > 0:
                w = (kl_div - kl_div.min()) / (kl_div.max() - kl_div.min() + 1e-8)
                entropys = entropys * w

    loss = entropys.mean(0)
    """
    # implementation version 2, compute loss, forward all batch, forward and backward selected samples again.
    # if x[ids1][ids2].size(0) != 0:
    #     loss = softmax_entropy(model(x[ids1][ids2])).mul(coeff).mean(0) # reweight entropy losses for diff. samples
    """
    if fishers is not None:
        ewc_loss = 0
        for name, param in model.named_parameters():
            if name in fishers:
                ewc_loss += fisher_alpha * (fishers[name][0] * (param - fishers[name][1]) ** 2).sum()
        loss += ewc_loss
    if x[ids1][ids2].size(0) != 0:
        loss.backward()
        optimizer.step()
    optimizer.zero_grad()
    if intermediate:
        return features, outputs, entropys.size(0), filter_ids_1[0].size(0), updated_probs
    return outputs, entropys.size(0), filter_ids_1[0].size(0), updated_probs
