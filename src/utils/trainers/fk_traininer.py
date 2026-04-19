import os
import torch
import torch.cuda
import torch.nn.functional
from rich.progress import track
from torch.profiler import profile, ProfilerActivity

from src.utils.datasets.fk_dataset import FKDataset
from src.utils.trainers.base import BaseTrainer
from src.utils.util import WithPlaceHolder
from tqdm import tqdm


class FKTrainer(BaseTrainer):
    """
    class to train and test the model
    """
    
    def _load_datasets(self):
        """
        load trainset and testset
        """
        self._trainset = FKDataset(config=self._trainset_config)
        self._testset = FKDataset(config=self._testset_config)
        # save trainset
        if self._trainset_config.max_samples is not None:
            trainset_path = os.path.join('experiments', self._robot_config.robot_name, 
                self._model_type, self._exp_name, 'data', 'trainset.pt')
            os.makedirs(os.path.dirname(trainset_path), exist_ok=True)
            save_dict = dict(
                qpos=self._trainset._qpos, 
            )
            torch.save(save_dict, trainset_path)
    
    def _test(self, step):
        """
        test the model
        """
        
        # test losses
        loss_lists = dict(loss=[])
        batch_size = self._config.batch_size
        
        with torch.no_grad():
            for _ in range(self._config.max_test_iters):
                
                # get data
                root_translation, root_rotation = self._testset.sample_root_pose(
                    batch_size, self._device)
                qpos = self._testset.sample_qpos(batch_size, self._device)
                link_poses = self._testset.cal_link_poses(root_translation, root_rotation, qpos)
                
                # compute loss
                link_poses_pred = self._model(root_translation, root_rotation, qpos)
                loss = torch.nn.functional.mse_loss(link_poses_pred, link_poses)
                
                # log
                loss_lists['loss'].append(loss.item())
        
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
                for cur_iter in tqdm(range(self._st_iter, iters + 1), 'training', 
                    total=iters - self._st_iter + 1, miniters=100):
                    
                    # get data
                    root_translation, root_rotation = self._trainset.sample_root_pose(
                        batch_size, self._device)
                    qpos = self._trainset.sample_qpos(batch_size, self._device)
                    link_poses = self._trainset.cal_link_poses(root_translation, root_rotation, qpos)
                    
                    # update model
                    self._optimizer.zero_grad()
                    link_poses_pred = self._model(root_translation, root_rotation, qpos)
                    loss = torch.nn.functional.mse_loss(link_poses_pred, link_poses)
                    loss.backward()
                    self._optimizer.step()
                    self._scheduler.step()
                    
                    # log
                    loss_dict = dict(loss=loss.item())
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
                prof.export_chrome_trace("traces/fk/trace.json")

        except KeyboardInterrupt:
            save_dict = dict(
                model=self._model, 
                optimizer=self._optimizer)
            self._logger.save(save_dict, 'model_last', cur_iter)
