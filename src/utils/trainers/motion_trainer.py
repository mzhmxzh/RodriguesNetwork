import os
import torch
import torch.cuda
import torch.nn.functional as F
from rich.progress import track
from torch.profiler import profile, ProfilerActivity

from src.utils.datasets.motion_dataset import (
    MotionDatasetSaved, 
    compare_qpos_traj,
    compare_rotation, 
    compare_translation,
)
from src.utils.trainers.base import BaseTrainer
from src.utils.util import WithPlaceHolder
from tqdm import tqdm

class MotionTrainer(BaseTrainer):
    """
    class to train and test the model
    """
    
    def _load_datasets(self):
        """
        load trainset and testset
        """
        self._trainset = MotionDatasetSaved(config=self._trainset_config)
        self._testset = MotionDatasetSaved(config=self._testset_config)
    
    def _test(self, step):
        """
        test the model
        """
        
        # test losses
        loss_lists = dict()
        batch_size = self._config.batch_size
        
        with torch.no_grad():
            for _ in range(self._config.max_test_iters):
                
                # get data
                qpos_traj = self._testset.sample_motion(batch_size, self._device)
                qpos_traj_obs = qpos_traj[:, :self._testset.num_frames_obs]
                qpos_traj_gt = qpos_traj[:, self._testset.num_frames_obs:]
                
                # compute loss
                qpos_traj_pred = self._model(qpos_traj_obs)
                loss = F.mse_loss(qpos_traj_pred, qpos_traj_gt)
                ee_translation_pred, ee_rotation_pred = self._trainset.cal_end_effector_pose(
                    qpos_traj_pred[:, -1])
                ee_translation_gt, ee_rotation_gt = self._trainset.cal_end_effector_pose(
                    qpos_traj_gt[:, -1])
                error_translation = compare_translation(ee_translation_pred, ee_translation_gt).mean()
                error_rotation = compare_rotation(ee_rotation_pred, ee_rotation_gt).mean()
                error_qpos_traj = compare_qpos_traj(qpos_traj_pred, qpos_traj_gt).mean()
                
                # log
                if _ == 0:
                    loss_lists['loss'] = [loss.item()]
                    loss_lists['error_qpos_traj'] = [error_qpos_traj.item()]
                    loss_lists['error_ee_trans'] = [error_translation.item()]
                    loss_lists['error_ee_rot'] = [error_rotation.item()]
                else:
                    loss_lists['loss'].append(loss.item())
                    loss_lists['error_qpos_traj'].append(error_qpos_traj.item())
                    loss_lists['error_ee_trans'].append(error_translation.item())
                    loss_lists['error_ee_rot'].append(error_rotation.item())
        
        loss_dict = dict()
        for key in loss_lists:
            loss_dict[key] = sum(loss_lists[key]) / len(loss_lists[key])
        self._logger.log(loss_dict, 'test', step)
        loss = loss_dict['loss']
        return loss
    
    def train(self):
        """
        train the model
        """
        
        self._model.train()
        best_test_loss = float('inf')
        batch_size = self._config.batch_size
        
        try:
            if self._profile:
                prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], profile_memory=True, record_shapes=True)
                iters = 10
            else:
                prof = WithPlaceHolder()
                iters = self._config.iters
            with prof:
                progress = \
                    track(range(self._st_iter, iters + 1), 'training', 
                          total=iters - self._st_iter + 1) \
                    if os.getenv('USE_RICH_PROGRESS') else \
                    tqdm(range(self._st_iter, iters + 1), 'training',
                         total=iters - self._st_iter + 1, miniters=100)
                for cur_iter in progress:
                    
                    # get data
                    qpos_traj = self._trainset.sample_motion(batch_size, self._device)
                    qpos_traj_obs = qpos_traj[:, :self._trainset.num_frames_obs]
                    qpos_traj_gt = qpos_traj[:, self._trainset.num_frames_obs:]
                    
                    # update model
                    self._optimizer.zero_grad()
                    qpos_traj_pred = self._model(qpos_traj_obs)
                    loss = F.mse_loss(qpos_traj_pred, qpos_traj_gt)
                    loss.backward()
                    self._optimizer.step()
                    self._scheduler.step()
                    
                    # log
                    ee_translation_pred, ee_rotation_pred = self._trainset.cal_end_effector_pose(
                        qpos_traj_pred[:, -1])
                    ee_translation_gt, ee_rotation_gt = self._trainset.cal_end_effector_pose(
                        qpos_traj_gt[:, -1])
                    error_translation = compare_translation(ee_translation_pred, ee_translation_gt).mean()
                    error_rotation = compare_rotation(ee_rotation_pred, ee_rotation_gt).mean()
                    error_qpos_traj = compare_qpos_traj(qpos_traj_pred, qpos_traj_gt).mean()
                    loss_dict = dict(
                        loss=loss.item(),
                        error_qpos_traj=error_qpos_traj.item(), 
                        error_ee_trans=error_translation.item(),
                        error_ee_rot=error_rotation.item()
                    )
                    self._logger.log(loss_dict, 'train', cur_iter)
                    
                    # save
                    if cur_iter % self._config.save_every == 0:
                        save_dict = dict(
                            model=self._model, 
                            optimizer=self._optimizer)
                        self._logger.save(save_dict, f'iter_{cur_iter // 1000}k', cur_iter)
                        self._logger.save(save_dict, 'model_last', cur_iter)
                    
                    # test
                    if cur_iter % self._config.test_every == 0:
                        self._model.eval()
                        
                        # test loss
                        loss = self._test(cur_iter)
                        self._logger.output(
                            f'iter_{cur_iter // 1000}k (test):  ' + \
                            f'loss={format(loss, ".6f")}')
                        if loss < best_test_loss:
                            best_test_loss = loss
                            save_dict = dict(
                                model=self._model, 
                                optimizer=self._optimizer)
                            self._logger.save(save_dict, 'model_best_test', cur_iter)
                        
                        self._model.train()
            if self._profile:
                print(prof.key_averages(group_by_input_shape=True).table(sort_by="cuda_time_total", row_limit=40))
                prof.export_chrome_trace("traces/motion/trace.json")

        except KeyboardInterrupt:
            save_dict = dict(
                model=self._model, 
                optimizer=self._optimizer)
            self._logger.save(save_dict, 'model_last', cur_iter)
