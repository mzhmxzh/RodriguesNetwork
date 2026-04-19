import os
import sys
import shutil
from typing import Union
import torch

from src.networks.base import build_model
from src.utils.logger import Logger
from src.utils.config import DotDict


class BaseTrainer:
    """
    class to train and test the model
    """
    def __init__(
        self, 
        project_name: str,
        entity: str,
        config: DotDict, 
        device: Union[str, torch.device], 
        robot_config: DotDict, 
        trainset_config: DotDict, 
        testset_config: DotDict, 
        network_config: DotDict, 
        exp_name: str, 
        model_type: str, 
        model_path: Union[str, None] = None, 
        overwrite: bool = False,
        resume: bool = False,
        profile: bool = False,
    ):
        """
        initialize Trainer
        
        Args:
        - project_name: str, name of the project (for wandb)
        - entity: str, name of the entity (for wandb)
        - config: dict, config for training
        - device: Union[str, torch.device], device to run the model
        - trainset_config: dict, config for trainset
        - testset_config: dict, config for testset
        - network_config: dict, config for network
        - exp_name: str, name of the experiment
        - model_type: str, type of model
        - model_path: Union[str, None], path to the model
        - overwrite: bool, whether to overwrite the existing experiment
        - resume: bool, whether to resume training
        - profile: bool, whether to profile the training
        """
        
        assert sum([model_path is not None, resume]) <= 1,\
            'atmost one of model_path and resume should be True'
        assert sum([overwrite, resume]) <= 1,\
            'atmost one of overwrite and resume should be True'
        
        self._config = config
        self._device = device
        self._robot_config = robot_config
        self._trainset_config = trainset_config
        self._trainset_config.robot_config = robot_config
        self._testset_config = testset_config
        self._testset_config.robot_config = robot_config
        self._network_config = network_config
        self._network_config.robot_config = robot_config
        self._network_config.dataset_config = trainset_config
        self._model_type = model_type
        self._model_path = model_path
        self._exp_name = exp_name
        self._overwrite = overwrite
        self._resume = resume
        self._profile = profile
        
        exp_path = os.path.join('experiments', robot_config.robot_name, 
            self._model_type, self._exp_name)
        if os.path.exists(exp_path):
            if not self._overwrite and not self._resume:
                raise FileExistsError(exp_path)
            elif self._overwrite:
                shutil.rmtree(exp_path)
        self._exp_path = exp_path
        
        self._logger = Logger(exp_path, project_name, entity)
        self._logger.output(f'exp_name: {self._exp_name}')
        self._logger.output(f'model_type: {self._model_type}')
        self._logger.output(' '.join(sys.argv))
        self._logger.output('')
        
        self._load_datasets()
        
        self._build_model()
    
    def _load_datasets(self):
        """
        load trainset and testset
        """
        raise NotImplementedError
    
    def _build_model(self):
        """
        build model
        """
        
        # model
        self._model, description = build_model(
            model_type=self._model_type,
            config=self._network_config,
        )
        self._model = self._model.to(self._device)
        self._logger.output(f'{self._model}')
        self._logger.output(description, True)
        
        # optimizer
        self._optimizer = torch.optim.Adam(
            [dict(params=self._model.parameters(), initial_lr=self._config.learning_rate)], 
            lr=self._config.learning_rate, 
            weight_decay=self._config.weight_decay)
        self._st_iter = 1
        
        # load checkpoint
        if self._resume:
            self._model_path = os.path.join(
                'experiments', self._model_type, self._exp_name, 'checkpoints/model_last.pt')
        if self._model_path is not None:
            checkpoint = torch.load(self._model_path, map_location='cpu')
            self._model.load_state_dict(checkpoint['model'])
            self._optimizer.load_state_dict(checkpoint['optimizer'])
            self._st_iter = checkpoint["iter"] + 1
            self._logger.output('using pretrained model', True)
            self._logger.output(f'model_path: {self._model_path}, iter: {checkpoint["iter"]}', True)
        
        # lr scheduler
        self._scheduler = torch.optim.lr_scheduler.MultiStepLR(
            self._optimizer, 
            milestones=self._config.lr_decay_milestones, 
            gamma=self._config.lr_decay_gamma, 
            last_epoch=self._st_iter)
    
    def train(self):
        """
        train the model
        """
        raise NotImplementedError
