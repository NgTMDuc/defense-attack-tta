import math
import torch
from torch import optim, nn

from src.data import load_dataset
from .eata import EATA
from .sar import SAR
from .tent import Tent
from .deyo import DeYO
from .sam import *
def op_copy(optimizer):
    for param_group in optimizer.param_groups:
        param_group["lr0"] = param_group["lr"]
    return optimizer

def setup_optimizer(params, cfg):
    if cfg.OPTIM.METHOD == "Adam":
        return optim.Adam(
            params,
            lr = cfg.OPTIM.LR,
            betas = (cfg.OPTIM.BETA, 0.999),
            weight_decay = cfg.OPTIM.WD
        )
    elif cfg.OPTIM.METHOD == "SGD":
        return optim.SGD(
            params,
            lr = cfg.OPTIM.LR,
            momentum = cfg.OPTIM.MOMENTUM,
            dampening = cfg.OPTIM.DAMPENING,
            weight_decay = cfg.OPTIM.WD,
            nesterov=cfg.OPTIM.NESTEROV
        )
    else:
        raise NotImplementedError

def setup_source(model, cfg = None):
    model.eval()
    return model, None

def setup_tent(model, cfg):
    model = Tent.configure_model(cfg, model)
    params, param_names = Tent.collect_params(model)
    optimizer = setup_optimizer(cfg, params)
    tent_model = Tent(model, optimizer, steps = cfg.OPTIM.STEPS,
                      episodic=cfg.MODEL.EPISODIC, defense_strategy=cfg.DEFENSE.STRATEGY)
    
    return tent_model, param_names

def setup_eata(model, num_classes, cfg):
    # Compute fisher information matrix
    batch_size_src = cfg.TEST.BATCH_SIZE if cfg.TEST.BATCH_SIZE > 1 else cfg.TEST.WINDOW_LENGTH
    fisher_dataset, fisher_loader = load_dataset(
        dataset = cfg.CORRUPTION.SOURCE_DATASET,
        split = "val" if cfg.CORRUPTION.SOURCE_DATASET == "imagenet" else "train",
        root = cfg.DATA_DIR, adaptation = cfg.MODEL.ADAPTATION,
        batch_size = batch_size_src,
        domain = cfg.CORRUPTION.SOURCE_DOMAIN
    )
    
    # Create sub dataset
    fisher_dataset = torch.utils.data.Subset(
        fisher_dataset, range(cfg.EATA.NUM_SAMPLES)
    )
    fisher_loader = torch.utils.data.DataLoader(
        fisher_dataset, batch_size = batch_size_src, shuffle = True,
        num_workers = cfg.TEST.NUM_WORKERS, pin_memory = True
    )
    
    model = EATA.configure_model(cfg, model)
    params, param_names = EATA.collect_params(model)
    ewc_optimizer = optim.SGD(params, 0.001)
    fishers = {}
    train_loss_fn = nn.CrossEntropyLoss().cuda()
    for iter_, batch in enumerate(fisher_loader, start=1):
        images = batch[0].cuda(non_blocking=True)
        outputs = model(images)
        _, targets = outputs.max(1)
        loss = train_loss_fn(outputs, targets)
        loss.backward()
        for name, param in model.named_parameters():
            if param.grad is not None:
                if iter_ > 1:
                    fisher = param.grad.data.clone().detach() ** 2 + fishers[name][0]
                else:
                    fisher = param.grad.data.clone().detach() ** 2
                if iter_ == len(fisher_loader):
                    fisher = fisher / iter_
                fishers.update({name: [fisher, param.data.clone().detach()]})
        ewc_optimizer.zero_grad()
    
    del ewc_optimizer
    
    optimizer  = setup_optimizer(cfg, params)
    eata_model = EATA(
        model,
        optimizer,
        steps = cfg.OPTIM.STEPS,
        episodic = cfg.MODEL.EPISODIC,
        fishers = fishers,
        fisher_alpha = cfg.EATA.FISHER_ALPHA,
                     e_margin=math.log(num_classes) * (0.40 if cfg.EATA.E_MARGIN_COE is None else cfg.EATA.E_MARGIN_COE),
                     d_margin=cfg.EATA.D_MARGIN,
                     defense_strategy=cfg.DEFENSE.STRATEGY
    )
    
    return eata_model, param_names

def setup_optimizer(cfg, params, lr_test=None):
    """Set up optimizer for tent adaptation.

    Tent needs an optimizer for test-time entropy minimization.
    In principle, tent could make use of any gradient optimizer.
    In practice, we advise choosing Adam or SGD+momentum.
    For optimization settings, we advise to use the settings from the end of
    trainig, if known, or start with a low learning rate (like 0.001) if not.

    For best results, try tuning the learning rate and batch size.
    """

    if lr_test is None:
        lr_test = cfg.OPTIM.LR

    if cfg.OPTIM.ADAPT == "sar":
        if cfg.OPTIM.METHOD == "Adam":
            return SAM(
                params,
                torch.optim.Adam,
                rho=0.05,
                lr=lr_test,
                weight_decay=cfg.OPTIM.WD,
            )
        elif cfg.OPTIM.METHOD == "SGD":
            return SAM(params, torch.optim.SGD, lr=lr_test, momentum=cfg.OPTIM.MOMENTUM)
    elif cfg.OPTIM.ADAPT == "sotta":
        return SAM(
            params,
            torch.optim.Adam,
            rho=0.05,
            lr=cfg.OPTIM.LR,
            weight_decay=0,
        )
    else:
        if cfg.OPTIM.METHOD == "Adam":
            return optim.Adam(
                params,
                lr=lr_test,
                betas=(cfg.OPTIM.BETA, 0.999),
                weight_decay=cfg.OPTIM.WD,
            )
        elif cfg.OPTIM.METHOD == "SGD":
            return optim.SGD(
                params,
                lr=lr_test,
                momentum=cfg.OPTIM.MOMENTUM,
                dampening=cfg.OPTIM.DAMPENING,
                weight_decay=cfg.OPTIM.WD,
                nesterov=cfg.OPTIM.NESTEROV,
            )

def setup_sar(model, num_classes, cfg):
    # from .sam import SAM
    # model = SAR.configure_model(cfg, model)
    # params, param_names = SAR.collect_params(model)
    # base_optimizer = torch.optim.SGD
    # if cfg.TEST.BATCH_SIZE == 1:
    #     lr = 2 * cfg.OPTIM.LR
    # else:
    #     lr = cfg.OPTIM.LR
    # optimizer = SAM(params, base_optimizer, lr = lr, momentum =0.9)
    params, _ = sam_collect_params(model, freeze_top=True)
    ema = None
    inner_opt = setup_optimizer(cfg, params)
    sar_model = SAR(model, inner_opt, 
                    lr = cfg.OPTIM.LR,
                    batch_size= cfg.TEST.BATCH_SIZE,
                    steps = cfg.OPTIM.STEPS,
                    num_classes=num_classes, episodic=cfg.MODEL.EPISODIC,
                    reset_constant=cfg.SAR.RESET_CONSTANT,
                    e_margin = math.log(num_classes) * (0.40 if cfg.SAR.E_MARGIN_COE is None else cfg.SAR.E_MARGIN_COE), cfg = cfg)
    
    return sar_model, None

def setup_deyo(model,
               num_classes, cfg):
    model = DeYO.configure_model(cfg, model)
    params, param_names = DeYO.collect_params(model)
    optimizer = setup_optimizer(cfg, params)

    deyo_model = DeYO(model, cfg, optimizer, steps = cfg.OPTIM.STEPS, episodic=cfg.MODEL.EPISODIC,
                      defense_strategy=cfg.DEFENSE.STRATEGY,
                      deyo_margin = math.log(num_classes) * cfg.DEYO.MARGIN,
                      margin_e0 = math.log(num_classes) * cfg.DEYO.MARGIN_E0
                      )
    return deyo_model, param_names
