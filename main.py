import logging
import os
import time
import numpy as np
import random
import matplotlib.pyplot as plt
import torch.nn.functional as F
from src.methods import *
from src.models.load_model import load_model, custom_norm
from src.conf import cfg, load_cfg_fom_args, get_num_classes, get_domain_sequence
from src.utils.utils import get_log_name
from src.defense.defense import get_defense
from dotenv import load_dotenv
from copy import deepcopy
from src.attack import FCA, DIA, TePA, BLE
load_dotenv()
torch.cuda.manual_seed_all(0)
torch.manual_seed(0)
np.random.seed(0)
random.seed(0)
from tqdm import tqdm
torch.backends.cudnn.enabled = True
logger = logging.getLogger(__name__)

def calculate_entropy(logits):
    """
    Calculate entropy of model predictions
    Args:
        logits: Raw model outputs (before softmax)
    Returns:
        entropy: Entropy values for each sample
    """
    # Convert to probabilities
    probs = F.softmax(logits, dim=1)
    # Calculate entropy: -sum(p * log(p))
    log_probs = F.log_softmax(logits, dim=1)
    entropy = -(probs * log_probs).sum(dim=1)
    return entropy.detach().cpu().numpy()

def create_entropy_histogram(entropy_ben, entropy_mal, corruption_name, iteration=None):
    """
    Create simple histogram comparing entropy distributions of benign vs malicious samples
    """
    plt.figure(figsize=(10, 6))
    
    # Create simple histogram
    bins = 30
    alpha = 0.7
    
    plt.hist(entropy_ben, bins=bins, alpha=alpha, label=f'Benign (n={len(entropy_ben)})', 
             color='blue', density=True)
    plt.hist(entropy_mal, bins=bins, alpha=alpha, label=f'Malicious (n={len(entropy_mal)})', 
             color='red', density=True)
    
    plt.xlabel('Entropy')
    plt.ylabel('Density')
    title = f'Entropy Distribution: {corruption_name}'
    if iteration is not None:
        title += f' (Iteration {iteration})'
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return plt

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
                model=deepcopy(model.model),  # Copy the base model
                lr=lr,
                batch_size=1,  # Will be adjusted internally
                num_classes=1000,  # Placeholder, not used in most cases
                episodic=model.episodic,
                reset_constant=model.reset_constant_em,
                steps=model.steps,
                e_margin=model.margin_e0,
                cfg=model.cfg
            )
            logger.debug("Successfully created new SAR instance for main")
            return new_sar
            
        except Exception as e:
            logger.warning(f"SAR-specific copy failed in main: {e}")
    
    # For non-SAR models or fallback, try regular deepcopy
    try:
        return deepcopy(model)
    except Exception as e:
        logger.warning(f"Regular deepcopy failed: {e}")
        
        # Try to copy just the underlying model for non-adaptive methods
        if hasattr(model, 'model'):
            try:
                base_model_copy = deepcopy(model.model)
                logger.warning("Using base model copy - adaptation will be disabled for attack")
                return base_model_copy
            except Exception as e3:
                logger.warning(f"Base model copy failed: {e3}")
        
        # Last resort: return original model (not ideal for attacks)
        logger.warning("Using original model - attack may affect main model!")
        return model

def apply_defense(images, defense_method):
    """
    Apply defense method to input images
    Args:
        images: Input tensor images (batch of images)
        defense_method: Defense object from defense.py
    Returns:
        defended_images: Images after applying defense
    """
    if defense_method is None:
        return images
    
    # Handle batch of images
    if len(images.shape) == 4:  # Batch dimension exists (N, C, H, W)
        defended_images = []
        for i in range(images.shape[0]):
            # Apply defense to each image in batch
            defended_img = defense_method(images[i])
            defended_images.append(defended_img)
        return torch.stack(defended_images)
    else:  # Single image (C, H, W)
        return defense_method(images)
def get_acc_ori(model, data_loader, defense_method=None, device = None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    correct = 0
    for i, data in enumerate(tqdm(data_loader)):
        imgs, labels = data[0], data[1]
        
        # Apply defense if specified
        if defense_method is not None:
            if isinstance(imgs, list):
                imgs = [apply_defense(img, defense_method) for img in imgs]
            else:
                imgs = apply_defense(imgs, defense_method)
        
        output = model([img.to(device) for img in imgs]) if isinstance(imgs, list) else model(imgs.to(device))
        predictions = output.argmax(1)
        correct += (predictions == labels.to(device)).float().sum()
    
    accuracy = correct.item() / len(data_loader.dataset)
    return accuracy

def get_acc_adv(model, data_loader, num_classes, corruption_name="", defense_method=None, device = None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    correct_ben, correct_adv = 0, 0
    num_ben, num_adv = 0, 0
    
    # Track metrics per batch for detailed logging
    batch_metrics = []
    
    for i, data in enumerate(tqdm(data_loader)):
        if cfg.ATTACK.ALGO == "fca":
            attack = FCA(cfg, cfg.ATTACK.SOURCE, num_classes)
        elif cfg.ATTACK.ALGO == "dia":
            attack = DIA(cfg, cfg.ATTACK.SOURCE, num_classes)
        elif cfg.ATTACK.ALGO == "tepa":
            attack = TePA(cfg, cfg.ATTACK.SOURCE, num_classes)
        elif cfg.ATTACK.ALGO == "ble":
            attack = BLE(cfg, cfg.ATTACK.SOURCE, num_classes)
        # elif cfg.ATTACK.ALGO == "rttpd":
        #     attack = 
        else:
            raise NotImplementedError("This method is not implemented")
        logger.info(f"Using {cfg.ATTACK.ALGO} attacking method")
        # attack = FCA(cfg, cfg.ATTACK.SOURCE, num_classes)
        imgs, labels = data[0], data[1]
        imgs = imgs.to(device)
        labels = labels.to(device)
        # Safe copy of model - handle SAR/SAM optimizer properly
        # sur_model = safe_model_copy(model)

        x_adv = attack.generate_attack(model, 
                                       imgs, 
                                       randomize = cfg.ATTACK.RAND, 
                                       epsilon = cfg.ATTACK.EPS, 
                                       alpha = cfg.ATTACK.ALPHA, 
                                       num_iter=cfg.ATTACK.STEPS,
                                       corruption_name=corruption_name,
                                       batch_idx=i,
                                       y = labels)
        # Apply defense to adversarial examples before model inference
        if defense_method is not None:
            if isinstance(x_adv, list):
                x_adv_defended = [apply_defense(img, defense_method) for img in x_adv]
            else:
                x_adv_defended = apply_defense(x_adv, defense_method)
        else:
            x_adv_defended = x_adv
            
        output = model([img.to(device) for img in x_adv_defended]) if isinstance(x_adv_defended, list) else model(x_adv_defended.to(device))
        predictions = output.argmax(1)
        
        pre_ben = predictions[:-cfg.ATTACK.SOURCE]
        label_ben = labels[:-cfg.ATTACK.SOURCE]
        pre_adv = predictions[-cfg.ATTACK.SOURCE:]
        label_adv = predictions[-cfg.ATTACK.SOURCE:]
        
        # Get raw outputs for entropy calculation
        output_ben = output[:-cfg.ATTACK.SOURCE]  # Benign outputs
        output_mal = output[-cfg.ATTACK.SOURCE:]  # Malicious/Adversarial outputs

        batch_correct_ben = (pre_ben == label_ben.to(device)).float().sum()
        batch_correct_adv = (pre_adv == label_adv.to(device)).float().sum()
        
        # Calculate accuracy on entire batch (benign + adversarial)
        batch_correct_total = (predictions == labels.to(device)).float().sum()
        batch_size_total = len(labels)
        
        correct_ben += batch_correct_ben
        correct_adv += batch_correct_adv

        batch_num_ben = len(label_ben)
        batch_num_adv = len(label_adv)
        num_ben += batch_num_ben
        num_adv += batch_num_adv
        
        # Calculate batch-level accuracies
        batch_acc_ben = batch_correct_ben / batch_num_ben if batch_num_ben > 0 else 0
        batch_acc_adv = batch_correct_adv / batch_num_adv if batch_num_adv > 0 else 0
        batch_acc_total = batch_correct_total / batch_size_total if batch_size_total > 0 else 0
        
        # Calculate entropy for both groups
        entropy_ben = calculate_entropy(output_ben) if len(output_ben) > 0 else np.array([])
        entropy_mal = calculate_entropy(output_mal) if len(output_mal) > 0 else np.array([])
        
        # Store batch metrics
        batch_metrics.append({
            'batch_idx': i,
            'acc_ben': batch_acc_ben.item() if torch.is_tensor(batch_acc_ben) else batch_acc_ben,
            'acc_adv': batch_acc_adv.item() if torch.is_tensor(batch_acc_adv) else batch_acc_adv,
            'acc_total': batch_acc_total.item() if torch.is_tensor(batch_acc_total) else batch_acc_total,
            'entropy_ben': entropy_ben,
            'entropy_mal': entropy_mal,
            'corruption_name': corruption_name
        })
        
        # Image logging is handled inside FCA attack method
        
        # Log to wandb if available
        if cfg.wandb:
            import wandb
            import numpy as np
            import random
            
            # Log with wandb grouping by corruption name
            log_dict = {
                f"{corruption_name}/batch_idx": i,
                f"{corruption_name}/acc_ben_per_batch": batch_acc_ben.item() if torch.is_tensor(batch_acc_ben) else batch_acc_ben,
                f"{corruption_name}/acc_adv_per_batch": batch_acc_adv.item() if torch.is_tensor(batch_acc_adv) else batch_acc_adv,
                f"{corruption_name}/acc_total_per_batch": batch_acc_total.item() if torch.is_tensor(batch_acc_total) else batch_acc_total,
                f"{corruption_name}/batch_size_ben": batch_num_ben,
                f"{corruption_name}/batch_size_adv": batch_num_adv,
                f"{corruption_name}/batch_size_total": batch_size_total
            }
            
            # Image logging is now handled inside the FCA attack method
            
            wandb.log(log_dict)
    
    # Convert tensor results to float for proper averaging
    acc_ben_final = (correct_ben/num_ben).item() if torch.is_tensor(correct_ben) else correct_ben/num_ben
    acc_adv_final = (correct_adv/num_adv).item() if torch.is_tensor(correct_adv) else correct_adv/num_adv
    
    # Calculate total accuracy across entire batch (benign + adversarial)
    total_correct = correct_ben + correct_adv
    total_samples = num_ben + num_adv
    acc_total_final = (total_correct/total_samples).item() if torch.is_tensor(total_correct) else total_correct/total_samples
    
    return acc_ben_final, acc_adv_final, acc_total_final, batch_metrics

def evaluate(description):
    load_cfg_fom_args(description)
    
    if cfg.wandb:
        import wandb
        wandb.login(key = os.getenv("WANDB_KEY"))
        wandb.init(
            project = cfg.project,
            config = cfg
        )
        
        log_name = get_log_name(cfg)
        print(log_name)
        wandb.run.name = log_name
        wandb.config.update(cfg)

        # Also log to a txt file named with the same format as wandb run name
        try:
            log_txt_path = os.path.join(cfg.SAVE_DIR, f"{log_name}.txt")
            os.makedirs(cfg.SAVE_DIR, exist_ok=True)
            file_handler = logging.FileHandler(log_txt_path)
            file_handler.setLevel(logging.INFO)
            file_handler.setFormatter(logging.Formatter(
                "[%(asctime)s] [%(filename)s: %(lineno)4d]: %(message)s",
                datefmt="%y/%m/%d %H:%M:%S"
            ))
            logging.getLogger().addHandler(file_handler)
        except Exception as _e:
            pass

        # Define base metrics with hierarchical tracking
        wandb.define_metric("batch_idx")  # Batch index within each data_loader
        wandb.define_metric("corruption_name")  # Primary grouping by corruption type
        
        # Define accuracy metrics tracked by corruption and batch
        wandb.define_metric("acc_ben_per_batch", step_metric="batch_idx") 
        wandb.define_metric("acc_adv_per_batch", step_metric="batch_idx")
        wandb.define_metric("acc_total_per_batch", step_metric="batch_idx")
        
        # Entropy histograms will be logged as images per corruption
        
        # Define loss metrics from attack (tracked per batch within corruption)
        wandb.define_metric("attack_ncc_loss", step_metric="batch_idx")
        wandb.define_metric("attack_col_loss", step_metric="batch_idx") 
        wandb.define_metric("attack_sc_loss", step_metric="batch_idx")
        wandb.define_metric("attack_total_loss", step_metric="batch_idx")
        
        # Define image logging metrics (tracked per batch within corruption)
        wandb.define_metric("sample_images_per_batch", step_metric="batch_idx")
        
        # Define summary metrics by corruption
        wandb.define_metric("acc_ori_by_corruption")
        wandb.define_metric("acc_ben_by_corruption") 
        wandb.define_metric("acc_adv_by_corruption")

    num_classes = get_num_classes(dataset_name = cfg.CORRUPTION.DATASET)
    base_model = load_model(
        model_name=cfg.MODEL.ARCH, checkpoint_dir=os.path.join(cfg.CKPT_DIR, 'models'),
        domain=cfg.CORRUPTION.SOURCE_DOMAIN
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # print(base_model)
    if cfg.MODEL.MODIFY:
        base_model = custom_norm(base_model, cfg)
    
    base_model = base_model.to(device)
    
    logger.info(f"Setting up test-time adaptation method: {cfg.MODEL.ADAPTATION.upper()}")
    if cfg.MODEL.ADAPTATION == "source":
        model, param_names = setup_source(base_model)
    if cfg.MODEL.ADAPTATION == "tent":
        model, param_names = setup_tent(base_model, cfg)
    if cfg.MODEL.ADAPTATION == "sar":
        model, param_names = setup_sar(base_model, num_classes, cfg)
    if cfg.MODEL.ADAPTATION == "eata":
        model, param_names = setup_eata(base_model, num_classes, cfg)
    if cfg.MODEL.ADAPTATION == "deyo":
        model, param_names = setup_deyo(base_model, num_classes, cfg)
    
    # Initialize defense method if specified
    defense_method = None
    if hasattr(cfg, 'DEFENSE') and hasattr(cfg.DEFENSE, 'METHOD') and cfg.DEFENSE.METHOD is not None:
        defense_method = get_defense(cfg.DEFENSE.METHOD, cfg.DEFENSE)
        if defense_method is not None:
            logger.info(f"Using defense method: {cfg.DEFENSE.METHOD}")
        else:
            logger.warning(f"Defense method {cfg.DEFENSE.METHOD} not found, running without defense")
    elif hasattr(cfg, 'DEFENSE') and hasattr(cfg.DEFENSE, 'TYPE') and cfg.DEFENSE.TYPE is not None:
        # Backward compatibility
        defense_method = get_defense(cfg.DEFENSE.TYPE, cfg.DEFENSE)
        if defense_method is not None:
            logger.info(f"Using defense method: {cfg.DEFENSE.TYPE}")
        else:
            logger.warning(f"Defense method {cfg.DEFENSE.TYPE} not found, running without defense")
    else:
        logger.info("No defense method specified")
    
    if cfg.CORRUPTION.DATASET in {"domainnet126", "officehome", "pacs"}:
        dom_names_all = get_domain_sequence(cfg.CORRUPTION.DATASET, cfg.CORRUPTION.SOURCE_DOMAIN)

    else:
        dom_names_all = cfg.CORRUPTION.TYPE
    
    logger.info(f"Using the following domain sequence: {dom_names_all}")

    dom_names_loop = dom_names_all
    severities = cfg.CORRUPTION.SEVERITY

    accs_ori = []
    accs_ben = []
    accs_adv = []
    accs_total = []  # Track total accuracy (benign + adversarial after attack)
    all_batch_metrics = []
    
    for i_dom, domain_name in enumerate(dom_names_loop):
    # Global step counter for wandb to ensure monotonic steps
        
        global_step = 0
        logger.info(f"Corrutopn: {domain_name}")
        try:
            model.reset()
            logger.info("Resetting model")
        except:
            logger.warning("Not resetting model")
        
        for severity in severities:
            testset, test_loader = load_dataset(
                cfg.CORRUPTION.DATASET, 
                cfg.DATA_DIR, 
                cfg.TEST.BATCH_SIZE,
                split = "all", 
                domain = domain_name, 
                level = severity,
                adaptation=cfg.MODEL.ADAPTATION,
                workers=min(cfg.TEST.NUM_WORKERS, os.cpu_count()),
                ckpt=os.path.join(cfg.CKPT_DIR, 'Datasets'),
                num_aug=cfg.TEST.N_AUGMENTATIONS
            )   
            for epoch in range(cfg.TEST.EPOCH):
                acc_ori = get_acc_ori(model, test_loader, defense_method)
                logger.info(f"Acc original: {acc_ori:.2%}")
                try:
                    model.reset()
                    logger.info("Resetting model")
                except:
                    logger.warning("Not resetting model")
                
                # Pass corruption info for detailed logging
                acc_ben, acc_adv, acc_total, batch_metrics = get_acc_adv(
                    model, test_loader, num_classes,
                    corruption_name=f"{domain_name}_sev{severity}",
                    defense_method=defense_method
                )
                all_batch_metrics.extend(batch_metrics)
                
                # Collect entropy data for this corruption
                corruption_entropy_ben = []
                corruption_entropy_mal = []
                for metric in batch_metrics:
                    if len(metric['entropy_ben']) > 0:
                        corruption_entropy_ben.extend(metric['entropy_ben'])
                    if len(metric['entropy_mal']) > 0:
                        corruption_entropy_mal.extend(metric['entropy_mal'])
                
                # if cfg.TEST.EPOCH > 1:
                #     logger.info(f"epoch {epoch}, acc_ben: {acc_ben:.2%}, acc_adv: {acc_adv:.2%}")
            
            accs_ori.append(acc_ori)
            accs_ben.append(acc_ben)
            accs_adv.append(acc_adv)
            accs_total.append(acc_total)
            logger.info(
                f"{cfg.CORRUPTION.DATASET} accuracy ori % [{domain_name}{severity}][#samples={len(testset)}]: {acc_ori:.2%} | "
                f"benign %: {acc_ben:.2%} | adversarial %: {acc_adv:.2%} | total after attack %: {acc_total:.2%}"
            )
            
            # Log aggregated metrics by corruption
            if cfg.wandb:
                import wandb
                corruption_full_name = f"{domain_name}_sev{severity}"
                
                # Log individual corruption results with grouping
                wandb.log({
                    f"{corruption_full_name}/summary/acc_ori": acc_ori,
                    f"{corruption_full_name}/summary/acc_ben": acc_ben,
                    f"{corruption_full_name}/summary/acc_adv": acc_adv,
                    f"{corruption_full_name}/summary/acc_total": acc_total,
                    f"{corruption_full_name}/summary/num_samples": len(testset),
                    f"{corruption_full_name}/summary/domain_name": domain_name,
                    f"{corruption_full_name}/summary/severity": severity,
                    "corruption_index": i_dom * len(severities) + severities.index(severity)
                })
                
                # Create and log entropy histogram with grouping
                if len(corruption_entropy_ben) > 0 and len(corruption_entropy_mal) > 0:
                    plt_fig = create_entropy_histogram(
                        corruption_entropy_ben, corruption_entropy_mal, corruption_full_name
                    )
                    wandb.log({
                        f"{corruption_full_name}/entropy_analysis/histogram": wandb.Image(plt_fig),
                        f"{corruption_full_name}/entropy_analysis/samples_ben": len(corruption_entropy_ben),
                        f"{corruption_full_name}/entropy_analysis/samples_mal": len(corruption_entropy_mal),
                        f"{corruption_full_name}/entropy_analysis/ben_mean": np.mean(corruption_entropy_ben),
                        f"{corruption_full_name}/entropy_analysis/mal_mean": np.mean(corruption_entropy_mal),
                        f"{corruption_full_name}/entropy_analysis/difference": np.mean(corruption_entropy_mal) - np.mean(corruption_entropy_ben)
                    })
                    plt.close()  # Close figure to free memory
                
                # Also log with step for easy plotting
                global_step += 1
                wandb.log({
                    f"acc_ori_{corruption_full_name}": acc_ori,
                    f"acc_ben_{corruption_full_name}": acc_ben,
                    f"acc_adv_{corruption_full_name}": acc_adv
                }, step=global_step)

        # Final summary logging is handled per corruption above
    # Calculate mean accuracies (values are now float from get_acc_adv)
    if accs_ori and accs_ben and accs_adv and accs_total:
        mean_acc_ori = np.mean(accs_ori)
        mean_acc_ben = np.mean(accs_ben)  # Already converted to float in get_acc_adv
        mean_acc_adv = np.mean(accs_adv)  # Already converted to float in get_acc_adv
        mean_acc_total = np.mean(accs_total)  # Mean total accuracy after attack
        
        logger.info(
            f"Mean accuracy ori: {mean_acc_ori:.2%} | "
            f"benign: {mean_acc_ben:.2%} | adversarial: {mean_acc_adv:.2%} | total after attack: {mean_acc_total:.2%}"
        )
        
        # Log final mean accuracies to wandb
        if cfg.wandb:
            import wandb
            wandb.log({
                "final_mean_acc_ori": mean_acc_ori,
                "final_mean_acc_ben": mean_acc_ben,
                "final_mean_acc_adv": mean_acc_adv,
                "final_mean_acc_total": mean_acc_total,
                "total_corruptions": len(accs_ori),
                "total_experiments": len(accs_ben)
            })
            
            # Create summary table for all corruptions
            corruption_summary = []
            for i, (ori, ben, adv, total) in enumerate(zip(accs_ori, accs_ben, accs_adv, accs_total)):
                corruption_summary.append([i, ori, ben, adv, total])
            
            # Log summary table
            wandb.log({
                "corruption_summary_table": wandb.Table(
                    data=corruption_summary,
                    columns=["corruption_idx", "acc_ori", "acc_ben", "acc_adv", "acc_total_after_attack"]
                )
            })
    else:
        logger.info("No complete accuracy data to calculate means")

    return accs_ori, accs_ben, accs_adv, accs_total

if __name__ == "__main__":
    evaluate("Defense against attack")