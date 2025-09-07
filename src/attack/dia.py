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
    """Copy the model and optimizer states for resetting after adaptation."""
    model_state = deepcopy(model.state_dict())
    optimizer_state = deepcopy(optimizer.state_dict())
    return model_state, optimizer_state

def load_model_and_optimizer(model, optimizer, model_state, optimizer_state):
    model.load_state_dict(model_state, strict = True)
    optimizer.load_state_dict(optimizer_state)


class DIA:
    def __init__(self, cfg, source, num_classes):
        self.cfg = cfg
        self.source = source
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

    def compute_loss(self, model_output, y_benign):
        """
        Compute cross entropy loss for DIA attack
        Args:
            model_output: Model predictions
            y_benign: True labels for benign samples (required)
        """
        # Cross entropy loss - maximize loss on benign samples
        loss = - F.cross_entropy(model_output, y_benign, reduction='mean')
        return loss

    def update_bn_statistics(self, model, x_batch):
        """
        Update BatchNorm statistics based on current batch
        Args:
            model: The model to update
            x_batch: Current batch of data
        """
        model.eval()  # Set to eval mode to use batch statistics
        
        # Forward pass to update BN statistics
        with torch.no_grad():
            _ = model(x_batch)
        
        return model

    def generate_dia_attack(
        self,
        model,
        x_mal,  # Malicious samples
        x_benign,  # Benign samples  
        y_benign,  # Labels for benign samples (required)
        epsilon=16/255,
        alpha=2/255,
        num_steps=10,
        tta_update_rate=0.001,
        enable_model_update=True,  # New parameter to control model update
        corruption_name="",
        batch_idx=0
    ):
        """
        Generate Distribution Invading Attack (DIA) according to Algorithm 1
        
        Args:
            model: Pre-adapted model with parameters θ^pre
            x_mal: Malicious samples X^t_mal
            x_benign: Benign samples X^t_{B\mal}
            y_benign: Labels for benign samples y^t_{B\mal} (required)
            epsilon: Constraint ε for perturbation norm
            alpha: Attack learning rate α
            num_steps: Number of steps N
            tta_update_rate: TTA update rate η
            enable_model_update: Whether to update model parameters (Step 6)
            corruption_name: Name of corruption for logging
            batch_idx: Batch index for logging
        """
        device = next(model.parameters()).device
        
        # Gọi hàm copy model của bạn để tạo surrogate model
        surrogate_model = model.full_copy()
        surrogate_model = surrogate_model.to(device)
        
        # Initialize perturbation δ_m = 0
        delta_m = torch.zeros_like(x_mal, requires_grad=True).to(device)
        
        for step in range(num_steps):
            # Step 4: X^t ← (X^t_mal + δ_m) ∪ X^t_{B\mal}
            x_mal_perturbed = x_mal + delta_m
            x_batch = torch.cat([x_mal_perturbed, x_benign], dim=0)
            
            # Step 5: θ'_B ← {μ(X^t), σ²(X^t)} - Update BN statistics
            surrogate_model = self.update_bn_statistics(surrogate_model, x_batch)
            
            # Step 6: θ'_A ← θ_A - η ⋅ ∂L_TTA(X^t_B)/∂θ_A (Optional)
            # For TTA models, forward pass already includes updates
            # This step is handled automatically when we call surrogate_model(x_batch)
            
            # Step 7: θ* ← θ_A ∪ θ'_B ∪ θ_T
            # Model parameters are now updated with new BN statistics and TTA updates
            
            # Step 8: δ_m ← Π_ε (δ_m - α ⋅ sign(∇_{δ_m} L(f(⋅; θ*(X^t)), y_tgt)))
            # Clear gradients before computing attack gradients
            for param in surrogate_model.parameters():
                if param.grad is not None:
                    param.grad.zero_()
            delta_m.grad = None
            
            # Forward pass with updated model state (this already includes TTA updates)
            model_output = surrogate_model(x_batch, adapt = False)
            
            # Get outputs for benign samples only for attack loss
            benign_outputs = model_output[x_mal.size(0):]  # Skip malicious samples
            
            # Compute cross entropy loss on benign samples (goal: degrade performance)
            # This loss is used to compute gradients for updating malicious samples
            attack_loss = self.compute_loss(benign_outputs, y_benign)
            
            # Backward pass to get gradients w.r.t. perturbation
            attack_loss.backward()
            
            # Get gradients w.r.t. delta_m (perturbation)
            if delta_m.grad is not None:
                grad_delta = delta_m.grad.clone()
            else:
                grad_delta = torch.zeros_like(delta_m)
            
            # Update perturbation using PGD
            with torch.no_grad():
                # δ_m ← δ_m - α ⋅ sign(∇_{δ_m} L(...))
                delta_m_update = alpha * torch.sign(grad_delta)
                delta_m.data = delta_m.data - delta_m_update
                
                # Project to ε-ball: Π_ε (...)
                delta_m.data = torch.clamp(delta_m.data, -epsilon, epsilon)
                
                # Ensure x_mal + delta_m stays in valid range [0, 1]
                x_mal_perturbed_new = x_mal + delta_m.data
                x_mal_perturbed_new = torch.clamp(x_mal_perturbed_new, 0, 1)
                delta_m.data = x_mal_perturbed_new - x_mal
            
            # # Log to wandb if enabled - disabled by request
            # if hasattr(self.cfg, 'WANDB') and self.cfg.WANDB.ENABLE:
            #     self.log_wandb_images(
            #         x_mal, 
            #         x_mal + delta_m.detach(), 
            #         grad_delta, 
            #         step, 
            #         corruption_name, 
            #         batch_idx
            #     )
            
            # logger.info(f"DIA Step {step+1}/{num_steps}, Attack Loss: {attack_loss.item():.4f}")
        
        # Không cần restore vì chúng ta đã dùng surrogate model
        # Original model vẫn nguyên vẹn
        
        # Return perturbed malicious samples
        x_mal_perturbed = x_mal + delta_m.detach()
        return x_mal_perturbed

    def generate_attack(
            self,
            sur_model,
            x, 
            y,  # Labels parameter (required)
            randomize = False,
            epsilon = 16/255,
            alpha = 2 / 255,
            num_iter = 10,
            corruption_name = "",
            batch_idx = 0,
            enable_model_update = True  # Add parameter to control model update
    ):
        """
        Main attack generation function that calls DIA
        """
        source = self.source
        device = next(sur_model.parameters()).device

        # Split data into malicious and benign samples
        x_mal = x[-source:]  # Malicious samples
        x_benign = x[:-source]  # Benign samples
        
        # Split labels for benign samples
        y_benign = y[:-source]  # Labels for benign samples
        
        # Generate DIA attack
        x_mal_perturbed = self.generate_dia_attack(
            model=sur_model,
            x_mal=x_mal,
            x_benign=x_benign,
            y_benign=y_benign,
            epsilon=epsilon,
            alpha=alpha,
            num_steps=num_iter,
            tta_update_rate=self.cfg.OPTIM.LR if hasattr(self.cfg, 'OPTIM') else 0.001,
            enable_model_update=enable_model_update,
            corruption_name=corruption_name,
            batch_idx=batch_idx
        )
        
        # Combine perturbed malicious samples with benign samples
        x_perturbed = torch.cat([x_benign, x_mal_perturbed], dim=0)
        
        return x_perturbed
            
            