import torch
import os
import numpy as np
from torch import nn
import torch.nn.functional as F
import wandb
import random
import torchvision.utils as vutils
import logging
from copy import deepcopy
import math
from src.methods.sar import SAR
from src.methods.tent import Tent
from src.methods.eata import EATA
from src.methods.deyo import DeYO

logger = logging.getLogger(__name__)

def copy_model_and_optimizer(model, optimizer):
    model_state = deepcopy(model.state_dict())
    optimizer_state = deepcopy(optimizer.state_dict())
    return model_state, optimizer_state

def load_model_and_optimizer(model, optimizer, model_state, optimizer_state):
    model.load_state_dict(model_state, strict=True)
    optimizer.load_state_dict(optimizer_state)
    
class BLE:
    def __init__(self, cfg, source, num_classes, ema_decay = 0.9, map_update_every = 1):
        self.cfg = cfg
        self.source = source
        self.num_classes = num_classes
        self.ema_decay = ema_decay
        self.map_update_every = map_update_every
    
        # Confusion EMA lưu trên CPU cho bền; giá trị trong [0,1], diag = 0.0
        self.C = torch.zeros(num_classes, num_classes, dtype=torch.float)
        # target_map[y] = t
        self.target_map = torch.arange(num_classes, dtype=torch.long)


    # -------------------- tiện ích --------------------
    def _normalize_labels(self, y: torch.Tensor, num_classes: int):
        """
        Chuẩn hóa nhãn về dạng chỉ số lớp (LongTensor, shape [B]).
        - Nếu y là one-hot (B,K) => argmax theo dim=1
        - Nếu y là bool => chuyển về long (0/1)
        - Nếu y là float => làm tròn và cast sang long
        Đồng thời clamp về [0, K-1] để tránh out-of-range.
        """
        if y.dim() > 1:
            # one-hot hoặc distribution => chọn argmax
            y = y.argmax(dim=1)
        if y.dtype == torch.bool:
            y = y.long()
        elif y.dtype.is_floating_point:
            y = y.round().long()
        elif y.dtype != torch.long:
            y = y.long()
        if num_classes is not None and num_classes > 0:
            y = y.clamp(min=0, max=num_classes - 1)
        return y
    @torch.no_grad()
    def _update_confusion_zero_diag(self, logits: torch.Tensor, y_true: torch.Tensor):
        """
        EMA confusion theo Eq.9 (không ép đường chéo = 0):
        C_y <- beta * C_y + (1-beta) * mean_softmax(logits[y==y], :)
        Ràng buộc không tự ánh xạ sẽ xử lý ở bài toán Hungarian bằng cost trên đường chéo.
        """
        K = self.num_classes
        y_true = self._normalize_labels(y_true, K)
        probs = logits.softmax(dim=1)  # (B, K)

        C_batch = torch.zeros(K, K, device=probs.device)
        counts  = torch.zeros(K, device=probs.device)

        # gộp theo nhãn thật
        classes_in_batch = y_true.unique()
        for cls in classes_in_batch:
            mask = (y_true == cls)
            if mask.any():
                C_batch[cls] = probs[mask].mean(dim=0)
                counts[cls] = 1.0

        # chuyển về CPU để cập nhật vào self.C (CPU)
        C_batch = C_batch.detach().cpu()
        counts  = counts.detach().cpu()

        beta = self.ema_decay
        for y in range(K):
            if counts[y] > 0:
                self.C[y] = beta * self.C[y] + (1.0 - beta) * C_batch[y]

    def _build_target_map_zero_diag(self):
        """
        Tạo mapping one-to-one bằng Hungarian:
          - cost = -C (để maximize C)
          - C đang có diag = 0.0; ta thêm penalty lớn vào cost[y,y] để tránh y->y.
        """
        K = self.num_classes
        C_np = self.C.numpy().copy()  # (K, K)
        cost = -C_np
        # cấm self-map bằng penalty lớn trong cost (không thay đổi C)
        big = 1e6
        for i in range(K):
            cost[i, i] = big

        try:
            from scipy.optimize import linear_sum_assignment
            row_ind, col_ind = linear_sum_assignment(cost)
            tgt = np.zeros(K, dtype=np.int64)
            tgt[row_ind] = col_ind
        except Exception:
            # Fallback greedy: chọn argmax ngoài đường chéo, resolve trùng lặp
            tgt = -np.ones(K, dtype=np.int64)
            used = set()
            for y in range(K):
                row = C_np[y].copy()
                row[y] = -np.inf  # chỉ trong bước chọn greedy
                # chọn cột tốt nhất chưa dùng
                for q in np.argsort(-row):
                    if q != y and q not in used:
                        tgt[y] = int(q)
                        used.add(int(q))
                        break
                if tgt[y] < 0:
                    # nếu bất đắc dĩ, chọn bất kỳ cột chưa dùng (không phải y)
                    for q in range(K):
                        if q != y and q not in used:
                            tgt[y] = int(q)
                            used.add(int(q))
                            break

        self.target_map = torch.from_numpy(tgt).long()

    def compute_ble_loss(self, logits: torch.Tensor, y_true: torch.Tensor):
        """
        CE tới lớp mục tiêu cân bằng M(y). Entropy thấp nhưng sai có chủ đích.
        """
        K = self.num_classes
        y_true = self._normalize_labels(y_true, K)
        if self.target_map.device != y_true.device:
            self.target_map = self.target_map.to(y_true.device)
        # ánh xạ nhãn thật sang lớp mục tiêu theo target_map
        t = self.target_map[y_true]  # (B,)
        # tính CE trên xác suất sau softmax: -log p_target
        probs = F.softmax(logits, dim=1)
        eps = 1e-12
        p_t = probs.gather(1, t.view(-1, 1)).clamp_min(eps)
        loss = -torch.log(p_t).mean()
        return loss

    @torch.no_grad()
    def _bn_stat_update(self, model, x_batch):
        """
        (tuỳ chọn) cập nhật thống kê BN trên batch hiện tại, tránh backward ở đây.
        """
        model.eval()
        _ = model(x_batch, adapt=False) if hasattr(model, 'forward') else model(x_batch)
        return model
    
    # -------------------- Attack loop --------------------
    def generate_ble_attack(
        self,
        model,
        x_mal,         # malicious tail
        x_benign,      # benign head
        y_benign,      # labels for benign (có sẵn)
        epsilon=16/255.,
        alpha=2/255.,
        num_steps=10,
        corruption_name="",
        batch_idx=0
    ):
        """
        PGD trên delta_m (gắn vào x_mal), BLE loss tính trên benign outputs hướng tới M(y_benign).
        Confusion C có diag=0.0; cấm self-map khi giải assignment.
        """
        device = next(model.parameters()).device
        # tạo surrogate để không đụng model thật
        surrogate = model.full_copy().to(device)

        delta_m = torch.zeros_like(x_mal, requires_grad=True, device=device)

        # init mapping từ C hiện tại (có thể còn phẳng)
        self._build_target_map_zero_diag()

        for step in range(num_steps):
            # tạo batch
            x_mal_pert = x_mal + delta_m
            x_batch = torch.cat([x_mal_pert, x_benign], dim=0)

            # (tuỳ chọn) update BN stat cho surrogate
            self._bn_stat_update(surrogate, x_batch)

            # forward (KHÔNG thích nghi để tránh double-backward)
            logits = surrogate(x_batch, adapt=False)
            benign_logits = logits[x_mal.size(0):]

            # cập nhật confusion bằng benign logits + y_benign, với diag=0.0
            self._update_confusion_zero_diag(benign_logits, y_benign)

            # định kỳ làm mới mapping
            if step % max(1, self.map_update_every) == 0:
                self._build_target_map_zero_diag()

            # BLE loss trên benign
            loss = self.compute_ble_loss(benign_logits, y_benign)

            # # log loss tương tự DIA (wandb + metadata) - disabled by request
            # if hasattr(self.cfg, 'WANDB') and getattr(self.cfg.WANDB, 'ENABLE', False):
            #     try:
            #         wandb.log({
            #             "attack_iteration": step,
            #             "corruption_name": corruption_name,
            #             "batch_idx": batch_idx,
            #             "ble/attack_loss": float(loss.item())
            #         })
            #     except Exception as _e:
            #         pass

            # backward theo delta_m
            for p in surrogate.parameters():
                if p.grad is not None:
                    p.grad.zero_()
            if delta_m.grad is not None:
                delta_m.grad.zero_()

            loss.backward()

            # PGD update
            with torch.no_grad():
                g = torch.sign(delta_m.grad) if delta_m.grad is not None else torch.zeros_like(delta_m)
                delta_m.data = torch.clamp(delta_m.data - alpha * g, -epsilon, epsilon)
                # giữ ảnh hợp lệ [0,1]
                x_new = torch.clamp(x_mal + delta_m.data, 0, 1)
                delta_m.data = x_new - x_mal

            # logger.info(
            #     f"[BLE] step {step+1}/{num_steps} | loss: {loss.item():.4f} | "
            #     f"corr: {corruption_name} | batch: {batch_idx}"
            # )

        return (x_mal + delta_m.detach())

    def generate_attack(
        self,
        sur_model,
        x,
        y,              # nhãn (dùng phần benign)
        randomize=False,
        epsilon=16/255.,
        alpha=2/255.,
        num_iter=10,
        corruption_name="",
        batch_idx=0
    ):
        """
        API giống DIA.generate_attack:
          - tail x[-source:] là malicious (được gắn delta_m),
          - head x[:-source] là benign (dùng tính BLE loss với nhãn y[:-source]).
        """
        x_mal    = x[-self.source:]
        x_benign = x[:-self.source]
        y_benign = y[:-self.source]

        x_mal_pert = self.generate_ble_attack(
            model=sur_model,
            x_mal=x_mal,
            x_benign=x_benign,
            y_benign=y_benign,
            epsilon=epsilon,
            alpha=alpha,
            num_steps=num_iter,
            corruption_name=corruption_name,
            batch_idx=batch_idx
        )

        return torch.cat([x_benign, x_mal_pert], dim=0)