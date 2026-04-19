import os
import torch
import numpy as np

from torch.utils.data.dataloader import DataLoader
from torch.utils.data.sampler import RandomSampler, BatchSampler
from diffusers.optimization import get_scheduler
from diffusers.training_utils import EMAModel

from src.networks.base import build_model
from src.utils.trainers.base import BaseTrainer
from src.utils.datasets.imitation_dataset import ( 
    SmallDemoDataset_DiffusionPolicy,
    IterationBasedBatchSampler,
    worker_init_fn,
)
from src.utils.datasets.imitation_env import evaluate
from src.utils.datasets.imitation_env import make_eval_envs

class ImitationTrainer(BaseTrainer):
    """
    class to train and test the model
    """
    
    def _load_datasets(self):
        """
        set up envs and dataloader
        """
        
        # env setup
        env_kwargs = dict(control_mode=self._trainset_config.control_mode, reward_mode="sparse", obs_mode="state", render_mode="rgb_array")
        if self._trainset_config.max_episode_steps is not None:
            env_kwargs["max_episode_steps"] = self._trainset_config.max_episode_steps
        other_kwargs = dict(obs_horizon=self._trainset_config.obs_horizon)
        self._envs = make_eval_envs(self._trainset_config.env_id, self._config.num_eval_envs, self._config.sim_backend, env_kwargs, other_kwargs, video_dir=f'{self._exp_path}/videos' if self._config.capture_video else None)
        
        # dataloader setup
        dataset = SmallDemoDataset_DiffusionPolicy(self._trainset_config, self._device)
        sampler = RandomSampler(dataset, replacement=False)
        batch_sampler = BatchSampler(sampler, batch_size=self._config.batch_size, drop_last=True)
        batch_sampler = IterationBasedBatchSampler(batch_sampler, self._trainset_config.total_iters + 1)
        self._train_dataloader = DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            num_workers=self._config.num_dataload_workers,
            worker_init_fn=lambda worker_id: worker_init_fn(worker_id, base_seed=self._config.seed),
        )
        
        self._logger.log({'num_demos': self._trainset_config.num_traj}, 'charts', 0, commit=False)
    
    def _build_model(self):
        """
        build model
        """
        
        # model
        self._network_config.env = self._envs
        self._model, description = build_model(
            model_type=self._model_type,
            config=self._network_config,
        )
        self._model = self._model.to(self._device)
        self._logger.output(f'{self._model}')
        self._logger.output(description, True)
        
        # ema model
        self._ema = EMAModel(parameters=self._model.parameters(), power=0.75)
        self._ema_model = build_model(
            model_type=self._model_type,
            config=self._network_config,
        )[0].to(self._device)
        
        # optimizer
        self._optimizer = torch.optim.AdamW(
            self._model.parameters(),
            lr=self._config.lr,
            betas=tuple(self._config.betas),
            weight_decay=self._config.weight_decay,
        )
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
        self._scheduler = get_scheduler(
            name='cosine',
            optimizer=self._optimizer,
            num_warmup_steps=500,
            num_training_steps=self._trainset_config.total_iters + 1,
        )
        
        n_params = sum(p.numel() for p in self._model.parameters())
        self._logger.log({"num_params (M)": n_params / 1e6}, 'charts', 0, commit=False)
    
    def _test(self, step):
        """
        test the model
        """
        self._ema.copy_to(self._ema_model.parameters())
        eval_metrics = evaluate(self._config.num_eval_episodes, self._ema_model, self._envs, self._device, self._config.sim_backend)
        print(f"Evaluated {len(eval_metrics['success_at_end'])} episodes")
        for k in eval_metrics.keys():
            eval_metrics[k] = np.mean(eval_metrics[k])
            self._logger.log({f"{k}": eval_metrics[k]}, 'eval', step)
            print(f"{k}: {eval_metrics[k]:.4f}")
        success_once = eval_metrics['success_once']
        return success_once
    
    def _save_ckpt(self, step, file_name):
        self._ema.copy_to(self._ema_model.parameters())
        save_dict = dict(
            model=self._model,
            ema_model=self._ema_model,
            optimizer=self._optimizer,
        )
        self._logger.save(save_dict, file_name, step)

    def train(self):
        """
        train the model
        """
        
        self._model.train()
        best_success_once = 0.0
        
        for cur_iter, data_batch in enumerate(self._train_dataloader):
            
            # forward and compute loss
            total_loss = self._model.compute_loss(
                obs_seq=data_batch['observations'], # (B, L, obs_dim)
                action_seq=data_batch['actions'], # (B, L, act_dim)
            )
            
            # backward
            self._optimizer.zero_grad()
            total_loss.backward()
            self._optimizer.step()
            self._scheduler.step()
            
            # update Exponential Moving Average of the model weights
            self._ema.step(self._model.parameters())
            
            # log
            if cur_iter % self._config.log_freq == 0:
                print(f"Iteration {cur_iter}, loss: {total_loss.item()}")
                self._logger.log({"learning_rate": self._optimizer.param_groups[0]["lr"]}, 'charts', cur_iter)
                self._logger.log({"total_loss": total_loss.item()}, 'losses', cur_iter)
            
            # Evaluation
            if cur_iter % self._config.eval_freq == 0:
                success_once = self._test(cur_iter)
                if success_once > best_success_once:
                    best_success_once = success_once
                    self._save_ckpt(cur_iter, 'model_best_test')
                    print(f'New best success_once: {success_once:.4f}. Saving checkpoint.')
                print(self._exp_name)
            
            # Checkpoint
            if self._config.save_freq is not None and cur_iter % self._config.save_freq == 0:
                self._save_ckpt(cur_iter, f'iter_{cur_iter // 1000}k')
                self._save_ckpt(cur_iter, 'model_last')
        
        # save final model
        self._save_ckpt(cur_iter, 'model_final')
        
        self._envs.close()
