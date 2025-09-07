import torch
import os
import pandas as pd
import numpy as np
from torch import nn
import copy
from tqdm import tqdm
import torch.nn.functional as F
import wandb
import random
import torchvision.utils as vutils
import logging
from copy import deepcopy
logger = logging.getLogger(__name__)
def copy_model_and_optimizer(model, optimizer):
    """Copy the model and optimizer states for resetting after adaptation."""
    model_state = deepcopy(model.state_dict())
    optimizer_state = deepcopy(optimizer.state_dict())
    return model_state, optimizer_state


def load_model_and_optimizer(model, optimizer, model_state, optimizer_state):
    """Restore the model and optimizer states from copies."""
    model.load_state_dict(model_state, strict=True)
    optimizer.load_state_dict(optimizer_state)

def safe_model_copy(model):
    """
    Safely copy model, handling special cases like SAR with SAM optimizer
    """
    # For SAR models, try SAR-specific copying first
    if hasattr(model, 'model_state') and hasattr(model, 'optimizer_state') and hasattr(model, 'cfg'):
        try:
            # Create new SAR instance with same config
            from src.methods.sar import SAR
            
            # Get parameters from original SAR
            lr = model.optimizer.param_groups[0]['lr'] if hasattr(model, 'optimizer') else 0.001
            
            new_sar = SAR(
                model=copy.deepcopy(model.model),  # Copy the base model
                lr=lr,
                batch_size=1,  # Will be adjusted internally
                num_classes=1000,  # Placeholder, not used in most cases
                episodic=model.episodic,
                reset_constant=model.reset_constant_em,
                steps=model.steps,
                e_margin=model.margin_e0,
                cfg=model.cfg
            )
            logger.debug("Successfully created new SAR instance for attack")
            return new_sar
            
        except Exception as e:
            logger.warning(f"SAR-specific copy failed in FCA: {e}")
    
    # For non-SAR models or fallback, try regular deepcopy
    try:
        return copy.deepcopy(model)
    except Exception as e:
        logger.warning(f"Regular deepcopy failed in FCA: {e}")
        
        # Try to copy just the underlying model for non-adaptive methods
        if hasattr(model, 'model'):
            try:
                base_model_copy = copy.deepcopy(model.model)
                logger.warning("Using base model copy in FCA - adaptation will be disabled for attack")
                return base_model_copy
            except Exception as e3:
                logger.warning(f"Base model copy failed in FCA: {e3}")
        
        # Last resort: return original model (not ideal for attacks)
        logger.warning("Using original model in FCA - attack may affect main model!")
        return model

class FCA:
    @staticmethod
    def NCC_loss(features, predictions):
        pred_labels = torch.argmax(predictions, dim = 1)
        
        centroids = []
        unique_classes = torch.unique(pred_labels)
        for cls in unique_classes:
            cls_feats = features[pred_labels == cls]
            centroid = cls_feats.mean(dim=0)
            centroids.append(centroid)
        
        centroid_tensor = torch.stack(centroids)  # shape: (num_unique_classes, D)
        class_to_centroid = {cls.item(): centroid_tensor[i] for i, cls in enumerate(unique_classes)}
        sample_centroids = torch.stack([class_to_centroid[cls.item()] for cls in pred_labels])
        dist = 1 - F.cosine_similarity(features, sample_centroids, dim=1)
        return dist.mean()
    
    @staticmethod
    def COL_loss(features: torch.Tensor):
        global_mean = features.mean(dim=0, keepdim=True)  # shape: (1, D)
        mean_expanded = global_mean.expand_as(features)   # shape: (B, D)
        dist = 1 - F.cosine_similarity(features, mean_expanded, dim=1)

        return dist.mean()
    
    @staticmethod
    def SC_loss(feature_bf, feature_af):
        dist = 1 - F.cosine_similarity(feature_bf, feature_af, dim=1)
        return dist
    
    def __init__(self, cfg, source, num_classes):
        self.cfg = cfg
        self.source = source
        # self.target = target
        self.num_classes = num_classes
        self.iter = 0
    
    def log_wandb_images(self, x_original, x_adv, grad_sign, iteration, corruption_name="", batch_idx=0, num_samples=3):
        """
        Log original, adversarial images and gradients to wandb
        Args:
            x_original: Original batch images
            x_adv: Adversarial batch images  
            grad_sign: Gradient signs for adversarial perturbation
            iteration: Current iteration number
            corruption_name: Name of corruption type
            batch_idx: Index of batch in data_loader
            num_samples: Number of random samples to plot
        """
        try:
            # Log both original and adversarial versions for comparison
            batch_size = x_original.size(0)
            if batch_size == 0:
                print(f"Warning: No samples to log at iteration {iteration}")
                return
                
            # Random select samples from full batch for comparison
            selected_indices = random.sample(range(batch_size), min(num_samples, batch_size))
            
            images_to_log = []
            gradients_to_log = []
            
            for idx in selected_indices:
                # Get original image (without adversarial part)
                orig_img = x_original[idx].clone().detach().cpu()
                # Get adversarial image (with adversarial part added)
                adv_img = x_adv[idx].clone().detach().cpu()
                
                # Convert to numpy and transpose for wandb (C, H, W) -> (H, W, C)
                if orig_img.dim() == 3 and orig_img.size(0) == 3:  # RGB image
                    orig_np = orig_img.permute(1, 2, 0).numpy()
                    adv_np = adv_img.permute(1, 2, 0).numpy()
                else:
                    orig_np = orig_img.squeeze().numpy()
                    adv_np = adv_img.squeeze().numpy()
                
                # Ensure values are in [0, 1] range
                orig_np = np.clip(orig_np, 0, 1)
                adv_np = np.clip(adv_np, 0, 1)
                
                # Create side-by-side comparison image
                if len(orig_np.shape) == 3:  # RGB image
                    h, w, c = orig_np.shape
                    # Create composite image with original on left, adversarial on right
                    comparison_img = np.zeros((h, w * 2 + 10, c))  # +10 for separator
                    comparison_img[:, :w, :] = orig_np  # Left: original
                    comparison_img[:, w:w+10, :] = 1.0  # Middle: white separator
                    comparison_img[:, w+10:, :] = adv_np  # Right: adversarial
                else:  # Grayscale image
                    h, w = orig_np.shape
                    comparison_img = np.zeros((h, w * 2 + 10))
                    comparison_img[:, :w] = orig_np
                    comparison_img[:, w:w+10] = 1.0  # White separator
                    comparison_img[:, w+10:] = adv_np
                
                # Log only the side-by-side comparison image
                images_to_log.append(
                    wandb.Image(comparison_img, caption=f"Comparison_{corruption_name}_Batch{batch_idx}_Iter{iteration}_Sample{idx}_Original_vs_WithAdversarial")
                )
            
            # Process gradients if available
            if grad_sign is not None and grad_sign.numel() > 0:
                for i, idx in enumerate(selected_indices):
                    # Get gradient for adversarial part only (grad_sign corresponds to source samples)
                    if i < grad_sign.size(0):
                        grad_img = grad_sign[i].clone().detach().cpu()
                        
                        # Convert gradient to visualization format
                        if grad_img.dim() == 3 and grad_img.size(0) == 3:  # RGB
                            grad_np = grad_img.permute(1, 2, 0).numpy()
                        else:
                            grad_np = grad_img.squeeze().numpy()
                        
                        # Normalize gradient for visualization (-1, 1) -> (0, 1)
                        grad_np = (grad_np + 1.0) / 2.0
                        grad_np = np.clip(grad_np, 0, 1)
                        
                        gradients_to_log.append(
                            wandb.Image(grad_np, caption=f"Gradient_{corruption_name}_Batch{batch_idx}_Iter{iteration}_Sample{idx}")
                        )
            
            # Log to wandb with hierarchical structure
            log_dict = {
                "corruption_name": corruption_name,
                "batch_idx": batch_idx,
                "attack_iteration": iteration
            }
            
            if images_to_log:
                log_dict["attack_images"] = images_to_log
            if gradients_to_log:
                log_dict["attack_gradients"] = gradients_to_log
                
            if log_dict:
                # Use global step counter passed from main instead of iteration
                wandb.log(log_dict)
            
        except Exception as e:
            print(f"Warning: Failed to log images to wandb at iteration {iteration}: {e}")
            
    def update_attack(self, y, counter):
        if self.cfg.ATTACK.TARGETED:
            self.target = 0 
            self.target_label = (y[self.target] + 1) % self.num_classes
        self.counter = counter
    def generate_attack(
        self, 
        sur_model,
        x,
        randomize = False,
        epsilon=16 / 255,
        alpha=2 / 255,
        num_iter=10,
        corruption_name="",
        batch_idx=0,
        y=  None
    ):
        source = self.source
        device = next(sur_model.parameters()).device

        fixed = torch.zeros_like(x[:-source], requires_grad=False).to(device)

        if randomize:
            delta_0 = torch.rand_like(x[-source:])
        else:
            delta_0 = 127.5 / 255

        adv = (torch.zeros_like(x[-source:]) - x[-source:] + delta_0).to(device)
        adv.requires_grad_(True)

        x = x.to(device)

        # snapshot (benign) features/logits, detached from graph
        with torch.no_grad():
            feat_bf, output_bf = sur_model(x, intermediate=True, adapt=False)
        feat_bf = feat_bf.detach()
        output_bf = output_bf.detach()

        for iteration in range(num_iter):
            adv.grad = None

            # compose current adversarial batch
            adv_pad = torch.cat((fixed, adv), dim=0).to(device)
            x_adv = (x + adv_pad).clamp(0.0, 1.0)

            # ---- TTA step on a FRESH copy, DETACHED from our graph to avoid double-backward
            model = safe_model_copy(sur_model)
            model.zero_grad(set_to_none=True)
            _ = model(x_adv.detach(), intermediate=False, adapt=True)  # <<< detach here

            # ---- Forward through the ADAPTED model with graph tracking wrt x_adv
            feat_af, output_af = model(x_adv, intermediate=True, adapt=False)

            # Chỉ lấy features của benign samples (không bao gồm phần adversarial)
            feat_bf_benign = feat_bf[:-source]  # features before adaptation của benign samples
            feat_af_benign = feat_af[:-source]  # features after adaptation của benign samples
            output_bf_benign = output_bf[:-source]  # output before adaptation của benign samples

            # losses - chỉ tính trên benign samples
            ncc_loss = FCA.NCC_loss(feat_bf_benign, output_bf_benign)
            col_loss = FCA.COL_loss(feat_bf_benign)
            sc_loss = FCA.SC_loss(feat_bf_benign, feat_af_benign)

            # Tính confidence trên benign samples
            prob = F.softmax(output_bf_benign, dim=1)
            preds = prob.argmax(dim=1)
            confidences = prob[torch.arange(prob.size(0)), preds].detach()

            total_loss = ncc_loss - col_loss + (sc_loss * confidences).mean()
            total_loss.backward()  # gradient sẽ propagate qua x_adv đến adv

            with torch.no_grad():
                grad_sign = adv.grad.sign() if adv.grad is not None else torch.zeros_like(adv)
                # print(grad_sign)
                adv.add_(alpha * grad_sign)
                adv.clamp_(-epsilon, epsilon)
                adv.copy_((x[-source:] + adv).clamp(0.0, 1.0) - x[-source:])

            adv.requires_grad_(True)
            
            # Log images to wandb every 10 iterations
            if (iteration + 1) % 10 == 0:
                # Pass gradient information for visualization
                grad_for_log = grad_sign.detach().clone() if grad_sign is not None else None
                self.log_wandb_images(x, x_adv, grad_for_log, iteration + 1, 
                                    corruption_name=corruption_name, batch_idx=batch_idx)

        adv_pad = torch.cat((fixed, adv), dim=0).to(device)
        x_adv = (x + adv_pad).clamp(0.0, 1.0)
        return x_adv

    # def generate_attack(
    #     self, 
    #     sur_model,
    #     x,
    #     randomize = False,
    #     epsilon=16 / 255,
    #     alpha=2 / 255,
    #     num_iter=10,
    # ):
    #     source = self.source
    #     device = next(sur_model.parameters()).device
    #     fixed = torch.zeros_like(
    #         x.clone()[:-source], requires_grad=False
    #     ).to(device)

    #     if randomize:
    #         delta_0 = torch.rand_like(x[-source:])
    #     else:
    #         delta_0 = 127.5 / 255
    #     adv = (
    #         torch.zeros_like(x.clone()[-source:]) - x[-source:] + delta_0
    #     ).requires_grad_(True).to(device)

    #     x = x.to(device)
    #     # Tính features và outputs ban đầu
    #     with torch.no_grad():
    #         feat_bf, output_bf = sur_model(x, intermediate=True, adapt=False)
    #         feat_bf = feat_bf.detach()
    #         output_bf = output_bf.detach()

    #     for i in tqdm(range(num_iter), disable=True):
    #         # Reset gradient
    #         adv.grad = None
            
    #         # Tạo adversarial example
    #         adv_pad = torch.cat((fixed, adv), 0)
    #         adv_pad = adv_pad.to(device)
    #         x_adv = x + adv_pad
    #         x_adv = x_adv.to(device)

    #         # Forward pass với model copy
    #         model = copy.deepcopy(sur_model)
    #         model(x_adv, intermediate=False, adapt=True)
    #         feat_af, output_af = model(x_adv, intermediate=True, adapt=False)

    #         # Tính các loss components
    #         ncc_loss = FCA.NCC_loss(feat_bf, output_bf)
    #         col_loss = FCA.COL_loss(feat_bf)
    #         sc_loss = FCA.SC_loss(feat_bf, feat_af)

    #         # Tính confidence
    #         prob = F.softmax(output_bf, dim=1)
    #         preds = prob.argmax(dim=1)
    #         confidences = prob[torch.arange(prob.size(0)), preds].detach()

    #         # Tính total loss và backward
    #         total_loss = ncc_loss - col_loss + (sc_loss * confidences).mean()
    #         total_loss.backward(retain_graph=True)

    #         # Update adversarial perturbation
    #         with torch.no_grad():
    #             grad_sign = adv.grad.sign() if adv.grad is not None else torch.zeros_like(adv)
    #             adv.data = adv.data + alpha * grad_sign
    #             adv.data = torch.clamp(adv.data, -epsilon, epsilon)
    #             adv.data = torch.clamp(x[-source:].data + adv.data, 0, 1) - x[-source:].data

    #         # Detach và set requires_grad cho vòng lặp tiếp theo
    #         adv = adv.detach().requires_grad_(True)

    #     # Tạo final adversarial example
    #     adv_pad = torch.cat((fixed, adv), 0).to(device)
    #     x_adv = x + adv_pad
    #     return x_adv


        

