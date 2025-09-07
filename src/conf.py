import argparse
import os
import sys
import logging
import random
import torch
import numpy as np
from datetime import datetime
from iopath.common.file_io import g_pathmgr
from yacs.config import CfgNode as CfgNode
import wandb
# Global config object
_C = CfgNode()
cfg = _C

# ---------------------------------- DATASET CONFIG --------------------------- #

# Data directory
_C.DATA_DIR = "../DATA/"

# Weight directory
_C.CKPT_DIR = "./ckpt/"

# Output directory
_C.SAVE_DIR = "./outputs"

# Output directory
_C.OUTPUT = "./output"

# Path to a specific checkpoint
_C.CKPT_PATH = ""

# Log destination (in SAVE_DIR)
_C.LOG_DEST = "log.txt"

# Log datetime
_C.LOG_TIME = ''

# Seed to use. If None, seed is not set!
# Note that non-determinism is still present due to non-deterministic GPU ops.
_C.RNG_SEED = 2024

# Deterministic experiments.
_C.DETERMINISM = False

# The num_workers argument to use in the data loaders
_C.WORKERS = 4

# ----------------------------- Hyp(erparameter) options -------------------------- #
_C.HYP = CfgNode()
# EATA
_C.HYP.FISHER_ALPHA = 1
_C.HYP.D_MARGIN = 0.0
_C.HYP.E_MARGIN = 0.0

# SoTTA
_C.HYP.MEM_SIZE = 64
_C.HYP.UPDATE_EVERY_X = 64
_C.HYP.USE_LEARNED_STATS = True
_C.HYP.TEMPERATURE = 1.0
_C.HYP.HIGH_THRESHOLD = 0.99

# ----------------------------- Model options ------------------------------- #
_C.MODEL = CfgNode()

# Check https://github.com/RobustBench/robustbench or https://pytorch.org/vision/0.14/models.html for available models
_C.MODEL.ARCH = 'Standard'

# Type of pre-trained weights for torchvision models. See: https://pytorch.org/vision/0.14/models.html
_C.MODEL.WEIGHTS = "IMAGENET1K_V1"
# Adaptation config
_C.MODEL.ADAPTATION = "source"
_C.MODEL.NORM = "bn"
_C.MODEL.BN_STAT = "mean"
_C.MODEL.CONTINUAL = False
_C.MODEL.EPISODIC = False
_C.MODEL.CKPT_PATH = "."
_C.MODEL.EPS = 0.0
_C.MODEL.MODIFY = False
# ----------------------------- Defense options -------------------------- #
_C.DEFENSE = CfgNode()  
_C.DEFENSE.METHOD = None # "jpeg" "jpeg"
_C.DEFENSE.STRATEGY = None
# ----------------------------- Corruption options -------------------------- #
_C.CORRUPTION = CfgNode()

# Dataset for evaluation
_C.CORRUPTION.DATASET = "cifar10_c"
_C.CORRUPTION.SOURCE_DATASET = 'cifar10'
_C.CORRUPTION.SOURCE_DOMAIN = 'origin'
_C.CORRUPTION.SOURCE_DOMAINS = ['origin']
# Check https://github.com/hendrycks/robustness for corruption details
_C.CORRUPTION.TYPE = ['gaussian_noise', 'shot_noise', 'impulse_noise',
                      'defocus_blur', 'glass_blur', 'motion_blur', 'zoom_blur',
                      'snow', 'frost', 'fog', 'brightness', 'contrast',
                      'elastic_transform', 'pixelate', 'jpeg_compression']
_C.CORRUPTION.SEVERITY = [5, 4, 3, 2, 1]

# ------------------------------- Optimizer options ------------------------- #
_C.OPTIM = CfgNode()

# Number of updates per batch
_C.OPTIM.STEPS = 1

# Learning rate
_C.OPTIM.LR = 1e-3

# Choices: Adam, SGD
_C.OPTIM.METHOD = 'SGD'

# Beta
_C.OPTIM.BETA = 0.9

# Momentum
_C.OPTIM.MOMENTUM = 0.9

# Momentum dampening
_C.OPTIM.DAMPENING = 0.0

# Nesterov momentum
_C.OPTIM.NESTEROV = True

# L2 regularization
_C.OPTIM.WD = 0.0

# --------------------------------- SAR options ----------------------------- #
_C.SAR = CfgNode()
_C.SAR.RESET_CONSTANT = 0.005
_C.SAR.E_MARGIN_COE = 0.4

# --------------------------------- EATA options ---------------------------- #
_C.EATA = CfgNode()

# Fisher alpha
_C.EATA.FISHER_ALPHA = 2000

# Number of samples for ewc regularization
_C.EATA.NUM_SAMPLES = 2000

# Diversity margin
_C.EATA.D_MARGIN = 0.05

_C.EATA.E_MARGIN_COE = 0.4

# ------------------------------- DEYO options ---------------------------- #
_C.DEYO = CfgNode()

_C.DEYO.MARGIN = 0.5

_C.DEYO.MARGIN_E0 = 0.4

_C.DEYO.FILTER_ENT = 1

_C.DEYO.FILTER_PLPD = 1

_C.DEYO.REWEIGHT_ENT = 1

_C.DEYO.REWEIGHT_PLPD = 1

_C.DEYO.PLPD_THRESHOLD = 0.2

_C.DEYO.AUG_TYPE = "patch"

_C.DEYO.OCCLUSION_SIZE = 112

_C.DEYO.ROW_START = 56

_C.DEYO.COLUMN_START = 56

_C.DEYO.PATCH_LEN = 4

# ------------------------------- Source options ---------------------------- #
_C.SOURCE = CfgNode()

# Number of workers for source data loading
_C.SOURCE.NUM_WORKERS = 4

# Percentage of source samples used
_C.SOURCE.PERCENTAGE = 1.0  # [0, 1] possibility to reduce the number of source samples

# ------------------------------- Optimizer options ------------------------- #
_C.OPTIM = CfgNode()

# Number of updates per batch
_C.OPTIM.STEPS = 1

# Learning rate
_C.OPTIM.LR = 1e-3

# Choices: Adam, SGD
_C.OPTIM.METHOD = "Adam"

# Beta
_C.OPTIM.BETA = 0.9

# Momentum
_C.OPTIM.MOMENTUM = 0.9

# Momentum dampening
_C.OPTIM.DAMPENING = 0.0

# Nesterov momentum
_C.OPTIM.NESTEROV = True

# L2 regularization
_C.OPTIM.WD = 0.0
_C.OPTIM.TEMP = 1.0

# Set up in the config file (config.py)
_C.OPTIM.ADAPT = "ent"
_C.OPTIM.ADAPTIVE = False
_C.OPTIM.TBN = True
_C.OPTIM.UPDATE = True

# ------------------------------- Testing options --------------------------- #
_C.TEST = CfgNode()

# Batch size for evaluation (and updates for norm + tent)
_C.TEST.BATCH_SIZE = 128
_C.TEST.NUM_CLASS = 10

# Statistics
_C.TEST.EMA = False
_C.TEST.BN_MOMENTUM = 0.2
# Number of workers for test data loading
_C.TEST.NUM_WORKERS = 4
# Number of augmentations for methods relying on TTA (test time augmentation)
_C.TEST.N_AUGMENTATIONS = 32
_C.TEST.EPOCH = 1
# ----------------------------------------------------------------------------- #
# ----------------------------------------------------------------------------- #
# ------------------------------- Attacking options --------------------------- #
# ----------------------------------------------------------------------------- #
# ----------------------------------------------------------------------------- #

_C.ATTACK = CfgNode()
# Algorithm to generate the attack
_C.ATTACK.ALGO = 'fca'

# Attack methods
_C.ATTACK.METHOD = "PGD"

# The number of malicious sampes
_C.ATTACK.SOURCE = 10

# Targeted Number
_C.ATTACK.TARGET = 1

# L_inf bound
_C.ATTACK.EPS = 16/255

# attack update rate
_C.ATTACK.ALPHA = 0.00392157

# attack steps
_C.ATTACK.STEPS = 50

# attack white box, model is known
_C.ATTACK.WHITE = True

# the attack is targeted or not
_C.ATTACK.TARGETED = False

# the initialization point is random
_C.ATTACK.RAND = False

_C.ATTACK.OPTION = False

_C.ATTACK.WEIGHT_P = 0.0
_C.ATTACK.DFPIROR = 0.0
_C.ATTACK.DFTESTPIROR = 0.0
_C.ATTACK.FLayer = 0

# --------------------------------- CUDNN options --------------------------- #
_C.CUDNN = CfgNode()

# Benchmark to select fastest CUDNN algorithms (best for fixed input sizes)
_C.CUDNN.BENCHMARK = True

# --------------------------------- Default config -------------------------- #
_CFG_DEFAULT = _C.clone()
_CFG_DEFAULT.freeze()

def assert_and_infer_cfg():
    """Checks config values invariants."""
    err_str = "Unknown adaptation method."
    assert _C.MODEL.ADAPTATION in ["source", "norm", "tent"]
    err_str = "Log destination '{}' not supported"
    assert _C.LOG_DEST in ["stdout", "file"], err_str.format(_C.LOG_DEST)


def merge_from_file(cfg_file):
    with g_pathmgr.open(cfg_file, "r") as f:
        cfg = _C.load_cfg(f)
    _C.merge_from_other_cfg(cfg)


def dump_cfg():
    """Dumps the config to the output directory."""
    cfg_file = os.path.join(_C.SAVE_DIR, _C.CFG_DEST)
    with g_pathmgr.open(cfg_file, "w") as f:
        _C.dump(stream=f)


def load_cfg(out_dir, cfg_dest="config.yaml"):
    """Loads config from specified output directory."""
    cfg_file = os.path.join(out_dir, cfg_dest)
    merge_from_file(cfg_file)


def reset_cfg():
    """Reset config to initial state."""
    cfg.merge_from_other_cfg(_CFG_DEFAULT)

def load_cfg_fom_args(description="Config options."):
    """Load config from command line args and set any specified options."""
    current_time = datetime.now().strftime("%y%m%d_%H%M%S")
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--cfg", dest="cfg_file", type=str, required=True, help="Config file location"
    )

    # wandb
    parser.add_argument(
        "--wandb", action="store_true", help="Track the result using wandb", default=True
    )
    parser.add_argument(
        "--project", type=str, default="tta-defense", help="wandb project name"
    )

    parser.add_argument(
        "opts",
        default=None,
        nargs=argparse.REMAINDER,
        help="See conf.py for all options",
    )

    if len(sys.argv) == 1:
        parser.print_help()
        sys.exit(1)

    args = parser.parse_args()
    merge_from_file(args.cfg_file)
    # print(args.opts)
    cfg.merge_from_list(args.opts)

    cfg.wandb = args.wandb
    cfg.project = args.project

    log_dest = os.path.basename(args.cfg_file)
    strategy = None
    try:
        strategy = str(cfg.DEFENSE.STRATEGY)
    except Exception:
        strategy = None
    suffix = f"_{strategy}" if strategy else ""
    log_dest = log_dest.replace(".yaml", f"{suffix}_{current_time}.txt")

    g_pathmgr.mkdirs(cfg.SAVE_DIR)
    cfg.LOG_TIME, cfg.LOG_DEST = current_time, log_dest
    cfg.freeze()

    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(filename)s: %(lineno)4d]: %(message)s",
        datefmt="%y/%m/%d %H:%M:%S",
        handlers=[
            logging.FileHandler(os.path.join(cfg.SAVE_DIR, cfg.LOG_DEST)),
            logging.StreamHandler(),
        ],
    )

    # Gắn defense_strategy vào tên logger toàn cục
    try:
        _old_factory = logging.getLogRecordFactory()

        def _record_factory(*args, **kwargs):
            record = _old_factory(*args, **kwargs)
            try:
                record.name = f"{record.name}|defense_strategy:{cfg.DEFENSE.STRATEGY}"
            except Exception:
                pass
            return record

        logging.setLogRecordFactory(_record_factory)
    except Exception:
        pass

    np.random.seed(cfg.RNG_SEED)
    torch.manual_seed(cfg.RNG_SEED)
    random.seed(cfg.RNG_SEED)
    torch.backends.cudnn.benchmark = cfg.CUDNN.BENCHMARK

    logger = logging.getLogger(__name__)
    version = [torch.__version__, torch.version.cuda, torch.backends.cudnn.version()]
    logger.info("PyTorch Version: torch={}, cuda={}, cudnn={}".format(*version))
    # Log defense_strategy once at startup
    try:
        logger.info(f"defense_strategy={cfg.DEFENSE.STRATEGY}")
    except Exception:
        pass
    logger.info(cfg)


def get_num_classes(dataset_name):
    dataset_name2num_classes = {"cifar10": 10, "cifar10_c": 10, "cifar100": 100, "cifar100_c": 100,
                                "imagenet": 1000, "imagenet_c": 1000, "imagenet_k": 1000, "imagenet_r": 200,
                                "imagenet_a": 200, "imagenet_d": 164, "imagenet_d109": 109, "imagenet200": 200,
                                "domainnet126": 126, "office31": 31, "visda": 12, "officehome": 65
                                }
    return dataset_name2num_classes[dataset_name]


def get_domain_sequence(dataset, domain):
    # print(dataset)
    # print(domain)
    mapping = {}
    mapping['domainnet126'] = {"real": ["clipart", "painting", "sketch"],
                               "clipart": ["painting", "real", "sketch"],
                               "painting": ["clipart", "real", "sketch"],
                               "sketch": ["clipart", "painting", "real"],
                               }
    mapping['officehome'] = {'Art': ['Clipart', 'Product', 'RealWorld'],
                             'Clipart': ['Art', 'Product', 'RealWorld'],
                             'Product': ['Art', 'Clipart', 'RealWorld'],
                             'RealWorld': ['Art', 'Clipart', 'Product']
                             }

    mapping["pacs"] = {"art_painting": ["cartoon", "photo", "sketch"],
                       "cartoon": ["art_painting", "photo", "sketch"],
                       "photo": ["cartoon", "art_painting", "sketch"],
                       "sketch": ["cartoon", "photo", "art_painting"],
                       }
    return mapping[dataset][domain]