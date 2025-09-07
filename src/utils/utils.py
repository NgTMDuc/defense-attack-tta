from datetime import datetime

def get_log_name(cfg):
    date = datetime.today().strftime("%y%m%d")
    # Attack method (algo) + fallback to METHOD if provided
    attack_method = getattr(cfg.ATTACK, 'ALGO', None) or getattr(cfg.ATTACK, 'METHOD', 'unknown')

    # Defense name
    defense = None
    if hasattr(cfg, 'DEFENSE') and hasattr(cfg.DEFENSE, 'METHOD') and cfg.DEFENSE.METHOD is not None:
        defense = cfg.DEFENSE.METHOD
    elif hasattr(cfg, 'DEFENSE') and hasattr(cfg.DEFENSE, 'TYPE') and cfg.DEFENSE.TYPE is not None:
        defense = cfg.DEFENSE.TYPE
    defense = defense if defense is not None else 'None'

    # Defense strategy
    defense_strategy = None
    if hasattr(cfg, 'DEFENSE') and hasattr(cfg.DEFENSE, 'STRATEGY') and cfg.DEFENSE.STRATEGY is not None:
        defense_strategy = str(cfg.DEFENSE.STRATEGY)
    defense_strategy = defense_strategy if defense_strategy is not None else 'None'

    # Dataset
    dataset = cfg.CORRUPTION.DATASET

    # Corruption type (single or multi)
    corr_type = cfg.CORRUPTION.TYPE
    if isinstance(corr_type, (list, tuple)):
        corruption = corr_type[0] if len(corr_type) == 1 else 'Multi'
    else:
        corruption = str(corr_type)

    # Level/Severity (single or multi)
    sev = cfg.CORRUPTION.SEVERITY
    if isinstance(sev, (list, tuple)):
        level = str(sev[0]) if len(sev) == 1 else 'Multi'
    else:
        level = str(sev)

    # UsingMedBN: dựa trên cfg.MODEL.MODIFY (true => dùng MedBN)
    using_medbn = bool(getattr(cfg.MODEL, 'MODIFY', False))
    using_medbn_str = 'MedBN' if using_medbn else 'MeanBN'

    # Model name
    model_name = cfg.MODEL.ARCH
    # Update algorithm (adaptation method)
    update_algo = str(getattr(cfg.MODEL, 'ADAPTATION', 'source'))

    # Final name: Attack_method-Defense-DefenseStrategy-Dataset-Corruption-Level-UsingMedBN-Models-UpdateAlgo
    base_name = f"{attack_method}-{defense}-{defense_strategy}-{dataset}-{corruption}-{level}-{using_medbn_str}-{model_name}-{update_algo}"
    # Prefix date for uniqueness
    return f"{date}-{base_name}"