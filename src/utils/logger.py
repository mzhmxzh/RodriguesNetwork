import os
import shutil
from os.path import join
import glob
import torch
import wandb

class Logger:
    def __init__(self, exp_path, project, entity):
        """
            automatically create experiment directory and save config
            config needs to have at least 'exp_name'
        """
        self.exp_path = exp_path
        self.checkpoints_path = join(exp_path, 'checkpoints')
        self.output_path = join(exp_path, 'output.txt')
        os.makedirs(self.checkpoints_path, exist_ok=True)
        self.output_file = open(self.output_path, 'a')
        self._save_code()
        if not self.exp_path.endswith('exp_tmp'):
            wandb.init(
                project=project, 
                entity=entity,
                name=self.exp_path,
                settings=wandb.Settings(start_method="fork"))
            wandb.run.log_code(root='./src')
            wandb.run.log_code(root='./configs')
            wandb.run.log_code(root='./tests')
    
    def _save_code(self):
        code_path = join(self.exp_path, 'code')
        os.makedirs(code_path, exist_ok=True)
        file_list = sorted(glob.glob(join('src', '**/*.py'), recursive=True)) + \
            sorted(glob.glob(join('configs', '**/*.yaml'), recursive=True)) + \
            sorted(glob.glob(join('tests', '**/*.py'), recursive=True))
        for source_path in file_list:
            dest_path = join(code_path, source_path)
            os.makedirs(os.path.dirname(dest_path), exist_ok=True)
            shutil.copy(source_path, dest_path)

    def log(self, dic: dict, mode: str, step: int, commit: bool=None):
        """
            log a dictionary, requires all values to be scalar
            mode is used to distinguish train, val, ...
            step is the iteration number
        """
        if not self.exp_path.endswith('exp_tmp'):
            wandb.log({f'{mode}/{k}': v for k, v in dic.items()}, step=step, commit=commit)
    
    def save(self, model_dict, name, iter):
        result_dict = dict(iter=iter)
        for model_name in model_dict:
            result_dict[model_name] = model_dict[model_name].state_dict()
        torch.save(result_dict, join(self.checkpoints_path, f'{name}.pt'))
    
    def output(self, str, write_to_stdout=False):
        self.output_file.write(str + '\n')
        self.output_file.flush()
        if write_to_stdout:
            print(str)
