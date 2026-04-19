import numpy as np


def build_model(model_type: str, config: dict):
    """
    build model from config
    """
    
    # build model
    if model_type == 'MLPFK':
        from src.networks.fk.mlp_fk import MLPFK
        model = MLPFK(config)
    elif model_type == 'RodriguesFK':
        from src.networks.fk.rodrigues_fk import RodriguesFK
        model = RodriguesFK(config)
    elif model_type == 'GCNFK':
        from src.networks.fk.gcn_fk import GCNFK
        model = GCNFK(config)
    elif model_type == 'BoTFK':
        from src.networks.fk.bot_fk import BoTFK
        model = BoTFK(config)
    elif model_type == 'BoTFKNoMix':
        from src.networks.fk.bot_fk import BoTFK
        model = BoTFK(config)
    elif model_type == 'TrFK':
        from src.networks.fk.bot_fk import BoTFK
        model = BoTFK(config)
    elif model_type == 'MLPMotion':
        from src.networks.motion.mlp_motion import MLPMotion
        model = MLPMotion(config)
    elif model_type == 'GCNMotion':
        from src.networks.motion.gcn_motion import GCNMotion
        model = GCNMotion(config)
    elif model_type == 'BoTMotion':
        from src.networks.motion.bot_motion import BoTMotion
        model = BoTMotion(config)
    elif model_type == 'TrMotion':
        from src.networks.motion.bot_motion import BoTMotion
        model = BoTMotion(config)
    elif model_type == 'RodriguesMotion':
        from src.networks.motion.rodrigues_motion import RodriguesMotion
        model = RodriguesMotion(config)
    elif model_type == 'UNetImitation':
        from src.networks.imitation.agent import Agent
        model = Agent(config)
    elif model_type == 'TrImitation':
        from src.networks.imitation.agent import Agent
        model = Agent(config)
    elif model_type == 'RodriguesImitation':
        from src.networks.imitation.agent import Agent
        model = Agent(config)
    else:
        raise ValueError(f'invalid model type: {model_type}')
    
    # count trainable parameters
    description = []
    model_parameters = filter(lambda p: p[1].requires_grad, model.named_parameters())
    params = sum([np.prod(p[1].size()) for p in model_parameters])
    description.append(f'Trainable parameters: {format(params / 1e6, ".2f")}M')
    submodules = model.named_children()
    for name, module in submodules:
        submodule_parameters = filter(lambda p: p.requires_grad, module.parameters())
        params = sum([np.prod(p.size()) for p in submodule_parameters])
        if params > 0:
            description.append(f'    ({name}): {format(params / 1e6, ".2f")}M')
    description = '\n'.join(description)
    
    return model, description
