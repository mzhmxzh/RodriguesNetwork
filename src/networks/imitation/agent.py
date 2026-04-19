import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

from src.networks.imitation.conditional_unet1d import ConditionalUnet1D
from src.networks.imitation.transformer_for_diffusion import TransformerForDiffusion
from src.networks.imitation.rodrigues_denoiser import RodriguesDenoiser


class Agent(nn.Module):
    def __init__(self, config):
        super().__init__()
        self._config = config
        env = config.env
        self.obs_horizon = config.obs_horizon
        self.act_horizon = config.act_horizon
        self.pred_horizon = config.pred_horizon
        assert len(env.single_observation_space.shape) == 2 # (obs_horizon, obs_dim)
        assert len(env.single_action_space.shape) == 1 # (act_dim, )
        assert (env.single_action_space.high == 1).all() and (env.single_action_space.low == -1).all()
        # denoising results will be clipped to [-1,1], so the action should be in [-1,1] as well
        self.act_dim = env.single_action_space.shape[0]

        if config.backbone == 'unet':
            self.noise_pred_net = ConditionalUnet1D(
                input_dim=self.act_dim, # act_horizon is not used (U-Net doesn't care)
                global_cond_dim=np.prod(env.single_observation_space.shape), # obs_horizon * obs_dim
                **config.backbone_params,
            )
        elif config.backbone == 'transformer':
            self.noise_pred_net = TransformerForDiffusion(
                input_dim=self.act_dim,
                output_dim=self.act_dim,
                horizon=self.pred_horizon,
                n_obs_steps=env.single_observation_space.shape[0],
                cond_dim=env.single_observation_space.shape[1], 
                **config.backbone_params,
            )
        elif config.backbone == 'rodrigues':
            self.noise_pred_net = RodriguesDenoiser(
                input_dim=self.act_dim, 
                act_horizon=self.pred_horizon,
                link_parent=[-1, 0, 1, 2, 3, 4, 5, 6],
                joint_parent=[0, 1, 2, 3, 4, 5, 6],
                global_cond_dim=np.prod(env.single_observation_space.shape), # obs_horizon * obs_dim
                **config.backbone_params,
            )
        else:
            raise ValueError(f"Unsupported backbone type: {config.backbone}")
        self.num_diffusion_iters = 100
        self.noise_scheduler = DDPMScheduler(
            num_train_timesteps=self.num_diffusion_iters,
            beta_schedule='squaredcos_cap_v2', # has big impact on performance, try not to change
            clip_sample=config.clip_sample, # clip output to [-1,1] to improve stability
            prediction_type='epsilon' # predict noise (instead of denoised action)
        )

    def compute_loss(self, obs_seq, action_seq):
        B = obs_seq.shape[0]
        device = obs_seq.device

        # observation as FiLM conditioning
        obs_cond = obs_seq.flatten(start_dim=1) # (B, obs_horizon * obs_dim)

        # sample noise to add to actions
        noise = torch.randn((B, self.pred_horizon, self.act_dim), device=device)

        # sample a diffusion iteration for each data point
        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps,
            (B,), device=device
        ).long()

        # add noise to the clean images(actions) according to the noise magnitude at each diffusion iteration
        # (this is the forward diffusion process)
        noisy_action_seq = self.noise_scheduler.add_noise(
            action_seq, noise, timesteps)

        # predict the noise residual
        noise_pred = self.noise_pred_net(
            noisy_action_seq, timesteps, obs_cond)

        return F.mse_loss(noise_pred, noise)

    def get_action(self, obs_seq):
        # init scheduler
        # self.noise_scheduler.set_timesteps(self.num_diffusion_iters)
        # set_timesteps will change noise_scheduler.timesteps is only used in noise_scheduler.step()
        # noise_scheduler.step() is only called during inference
        # if we use DDPM, and inference_diffusion_steps == train_diffusion_steps, then we can skip this

        # obs_seq: (B, obs_horizon, obs_dim)
        B = obs_seq.shape[0]
        with torch.no_grad():
            obs_cond = obs_seq.flatten(start_dim=1) # (B, obs_horizon * obs_dim)

            # initialize action from Guassian noise
            noisy_action_seq = torch.randn((B, self.pred_horizon, self.act_dim), device=obs_seq.device)

            for k in self.noise_scheduler.timesteps:
                # predict noise
                noise_pred = self.noise_pred_net(
                    noisy_action_seq,
                    k,
                    obs_cond,
                )

                # inverse diffusion step (remove noise)
                noisy_action_seq = self.noise_scheduler.step(
                    model_output=noise_pred,
                    timestep=k,
                    sample=noisy_action_seq,
                ).prev_sample

        # only take act_horizon number of actions
        start = self.obs_horizon - 1
        end = start + self.act_horizon
        return noisy_action_seq[:, start:end] # (B, act_horizon, act_dim)
