import numpy as np
import torch
from pytorch3d.transforms import quaternion_to_matrix

from src.utils.robot_model import RobotModel
from src.utils.config import DotDict


class FKDataset:
    """
    class to sample qpos and root pose, and calculate link poses for the robot model
    """
    
    def __init__(
        self, 
        config: DotDict, 
    ):
        """
        initialize FKDataset
        
        Args:
        - config: DotDict, config for the dataset
        """
        
        self._config = config
        self._robot_model = RobotModel(config.robot_config)
        self._type = config.type
        self._qpos_lower = torch.tensor([
            config.joints_lower[joint] for joint in config.robot_config.joint_names],
            dtype=torch.float32)
        self._qpos_upper = torch.tensor([
            config.joints_upper[joint] for joint in config.robot_config.joint_names],
            dtype=torch.float32)
        if self._config.trainset_path is not None:
            trainset_dict = torch.load(self._config.trainset_path)
            self._qpos = trainset_dict['qpos']
            self._max_samples = self._qpos.size(0)
            print(f'loaded trainset from {self._config.trainset_path}: {self._max_samples} samples')
        elif self._config.max_samples is not None:
            self._max_samples = self._config.max_samples
            self._qpos = self.sample_qpos(self._max_samples)
    
    def sample_qpos(
        self, 
        batch_size,
        device='cpu', 
    ):
        """
        sample qpos from the robot model
        
        Args:
        - batch_size: int, batch size
        - device: str, device to run the model
        
        Returns:
        - qpos: torch.Tensor[batch_size, num_joints], qpos sampled from the robot model
        """
        
        if '_qpos' in self.__dict__:
            indices = torch.randint(0, self._max_samples, (batch_size,))
            qpos = self._qpos[indices].to(device)
            return qpos
        
        qpos = torch.rand([batch_size, len(self._robot_model.joint_names)], 
            dtype=torch.float32, device=device)
        qpos_lower = self._qpos_lower.to(device)
        qpos_upper = self._qpos_upper.to(device)
        qpos = qpos_lower + qpos * (qpos_upper - qpos_lower)
        
        return qpos
    
    def sample_root_pose(
        self, 
        batch_size, 
        device='cpu',
    ):
        """
        sample root pose from the robot model
        
        Args:
        - batch_size: int, batch size
        - device: str, device to run the model
        
        Returns:
        - root_translation: torch.Tensor[batch_size, 3], root translation sampled from the robot model
        - root_rotation: torch.Tensor[batch_size, 3, 3], root rotation sampled from the robot model
        """
        if self._config.root_fixed:
            root_translation = torch.zeros([batch_size, 3], dtype=torch.float32, device=device)
            root_rotation = torch.eye(3, dtype=torch.float32, device=device).unsqueeze(0).repeat(batch_size, 1, 1)
            return root_translation, root_rotation
        root_translation = torch.rand([batch_size, 3], dtype=torch.float32, device=device)
        root_translation = self._config.root_translation_lower + root_translation * (
            self._config.root_translation_upper - self._config.root_translation_lower)
        root_rotation_quat = 2 * torch.rand([batch_size, 4], dtype=torch.float32, device=device) - 1
        identity = torch.tensor([1, 0, 0, 0], dtype=torch.float32, device=device)
        length = torch.norm(root_rotation_quat, p=2, dim=-1, keepdim=True)
        root_rotation_quat = torch.where(length < 1e-6, identity, root_rotation_quat / length)
        root_rotation = quaternion_to_matrix(root_rotation_quat)
        
        return root_translation, root_rotation
    
    def cal_link_poses(
        self, 
        root_translation: torch.Tensor,
        root_rotation: torch.Tensor,
        qpos: torch.Tensor, 
    ):
        """
        calculate pose vectors of all links, cat[trans, rot_mat.flatten()],
        ordered by config.robot_config.link_names
        
        Args:
        - qpos: torch.Tensor[batch_size, num_joints], qpos of the robot model
        
        Returns:
        - link_poses: torch.Tensor[batch_size, num_links * 12], pose vectors of all links
        """
        
        local_translations, local_rotations = self._robot_model.forward_kinematics(qpos_dict={
            joint: qpos[:, i] for i, joint in enumerate(self._config.robot_config.joint_names)})
        link_translations = { link: 
            torch.einsum('bij,bj->bi', root_rotation, local_translations[link]) + root_translation
            for link in self._config.robot_config.link_names }
        link_rotations = { link: root_rotation @ local_rotations[link]
            for link in self._config.robot_config.link_names }
        link_poses = torch.cat([
            torch.cat([link_translations[link_name], 
                       link_rotations[link_name].reshape(-1, 9)], dim=-1)
            for link_name in self._config.robot_config.link_names], dim=-1)
        
        return link_poses
