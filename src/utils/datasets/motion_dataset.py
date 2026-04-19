import torch
import torch.nn.functional as F
from pytorch3d.transforms import quaternion_to_matrix, so3_log_map, matrix_to_quaternion

from src.utils.robot_model import RobotModel
from src.utils.config import DotDict
from src.utils.util import proper_svd, slerp

def compute_loss(
    qpos_traj_pred: torch.Tensor,
    qpos_traj_gt: torch.Tensor,
):
    """
    compute loss
    
    Args:
    - qpos_traj_pred: torch.Tensor[batch_size, num_frames, num_joints], predicted joint angles
    - qpos_traj_gt: torch.Tensor[batch_size, num_frames, num_joints], ground truth joint angles
    
    Returns:
    - loss: torch.Tensor[1], loss
    """
    
    loss = F.mse_loss(qpos_traj_pred, qpos_traj_gt)
    return loss

def compare_translation(
    translation: torch.Tensor,
    translation_pred: torch.Tensor,
):
    """
    compare translation and translation_pred
    
    Args:
    - translation: torch.Tensor[batch_size, 3], translation
    - translation_pred: torch.Tensor[batch_size, 3], predicted translation
    
    Returns:
    - error_trans: torch.Tensor[batch_size], distance (mm)
    """
    error_trans = torch.norm(translation - translation_pred, p=2, dim=-1)
    error_trans = error_trans * 1000
    return error_trans

def compare_rotation(
    rotation: torch.Tensor,
    rotation_pred: torch.Tensor,
):
    """
    compare rotation and rotation_pred
    
    Args:
    - rotation: torch.Tensor[batch_size, 3, 3], rotation
    - rotation_pred: torch.Tensor[batch_size, 3, 3], predicted rotation
    
    Returns:
    - error_rot: torch.Tensor[batch_size], angle (degree)
    """
    relative_rotation = torch.matmul(rotation, rotation_pred.transpose(1, 2))
    log_relative_rotation = so3_log_map(proper_svd(relative_rotation))
    error_rot = torch.norm(log_relative_rotation, p=2, dim=-1)
    error_rot = error_rot * 180 / torch.pi
    return error_rot

def compare_qpos_traj(
    qpos_traj_pred: torch.Tensor,
    qpos_traj_gt: torch.Tensor,
):
    """
    compare qpos and qpos_pred
    
    Args:
    - qpos_pred: torch.Tensor[batch_size, num_frames_pred, num_joints], qpos
    - qpos_gt: torch.Tensor[batch_size, num_frames_pred, num_joints], predicted qpos
    
    Returns:
    - error_qpos: torch.Tensor[batch_size], mean angle (degree)
    """
    error_qpos = torch.mean(torch.abs(qpos_traj_pred - qpos_traj_gt), dim=[1, 2])
    error_qpos = error_qpos * 180 / torch.pi
    return error_qpos


class MotionDatasetSaved:
    """
    class to load the saved motion prediction dataset
    """
    
    def __init__(
        self, 
        config: DotDict, 
    ):
        """
        initialize MotionDatasetSaved
        
        Args:
        - config: DotDict, config for the dataset
        - device: str, device to run the model
        """
        
        self._config = config
        qpos_traj_dict = torch.load(config.dataset_path, map_location='cpu', weights_only=True)
        self._qpos_traj = torch.stack([qpos_traj_dict[joint] 
            for joint in config.robot_config.joint_names], dim=-1)
        self.num_samples = len(self._qpos_traj)
        self.num_frames = self._qpos_traj.size(1)
        self.num_frames_obs = config.num_frames_obs
        self.num_frames_pred = self.num_frames - self.num_frames_obs
        
        self._robot_model = RobotModel(config.robot_config)
        
        print(f"Loaded dataset: {config.dataset_path}, num_samples: {self.num_samples}, num_frames: {self.num_frames}")
        
        assert self.num_frames == config.num_frames
    
    def __len__(self):
        """
        get the length of the dataset
        
        Returns:
        - num_samples: int, number of samples in the dataset
        """
        
        return self.num_samples
    
    def sample_motion(
        self, 
        batch_size,
        device='cpu',
    ):
        """
        sample motion from the dataset
        
        Args:
        - batch_size: int, batch size
        - device: str, device to run the model
        
        Returns:
        - qpos_traj: torch.Tensor[batch_size, num_frames, num_joints], qpos trajectory
        - success: torch.Tensor[batch_size], success flag
        """
        
        indices = torch.randint(0, self.num_samples, (batch_size,))
        qpos_traj = self._qpos_traj[indices].to(device)
        
        return qpos_traj

    def get_iterator(
        self, 
        batch_size: int,
    ):
        """
        get iterator for the dataset
        
        Args:
        - batch_size: int, batch size
        
        Returns:
        - iterator: iterator, iterator for the dataset
        """
        
        for i in range(0, self.num_samples, batch_size):
            qpos_traj = self._qpos_traj[i:i + batch_size]
            if len(qpos_traj) < batch_size:
                break
            yield qpos_traj
    
    def cal_end_effector_pose(
        self, 
        qpos: torch.Tensor, 
    ):
        """
        calculate end effector pose
        
        Args:
        - qpos: torch.Tensor[batch_size, num_joints], qpos of the robot model
        
        Returns:
        - ee_translation: torch.Tensor[batch_size, 3], end effector translation
        - ee_rotation: torch.Tensor[batch_size, 3, 3], end effector rotation
        """
        
        link_translations, link_rotations = self._robot_model.forward_kinematics(qpos_dict={
            joint: qpos[:, i] for i, joint in enumerate(self._config.robot_config.joint_names)})
        ee_translation = link_translations[self._config.ee_link]
        ee_rotation = link_rotations[self._config.ee_link]
        
        return ee_translation, ee_rotation


class MotionDataset:
    """
    class to sample from the motion prediction dataset
    """
    
    def __init__(
        self, 
        config: DotDict, 
    ):
        """
        initialize IKDataset
        
        Args:
        - config: DotDict, config for the dataset
        """
        
        self._config = config
        self._robot_model = RobotModel(config.robot_config)
        self._qpos_lower = torch.tensor([
            config.joints_lower[joint] for joint in config.robot_config.joint_names],
            dtype=torch.float32)
        self._qpos_upper = torch.tensor([
            config.joints_upper[joint] for joint in config.robot_config.joint_names],
            dtype=torch.float32)
    
    def sample_motion(
        self, 
        batch_size,
        device='cpu',
    ):
        """
        sample motion from the dataset
        
        Args:
        - batch_size: int, batch size
        - device: str, device to run the model
        
        Returns:
        - qpos_traj: torch.Tensor[batch_size, num_frames, num_joints], qpos trajectory
        - success: torch.Tensor[batch_size], success flag
        """
        
        # sample start and end qpos
        qpos_start = self.sample_qpos(batch_size, device)
        qpos_end = self.sample_qpos(batch_size, device)
        
        # compute end effector poses
        ee_translation_start, ee_rotation_start = self.cal_end_effector_pose(qpos_start)
        ee_translation_end, ee_rotation_end = self.cal_end_effector_pose(qpos_end)
        ee_quaternion_start = matrix_to_quaternion(ee_rotation_start)
        ee_quaternion_end = matrix_to_quaternion(ee_rotation_end)
        
        # interpolate end effector poses
        num_frames = self._config.num_frames
        ee_translation_traj, ee_quaternion_traj = self.interpolate_end_effector_pose(
            ee_translation_start, ee_quaternion_start, 
            ee_translation_end, ee_quaternion_end, 
            num_frames)
        
        # inverse kinematics
        result = self._robot_model.inverse_kinematics(
            ee_translation_traj.reshape(-1, 3),
            ee_quaternion_traj.reshape(-1, 4))
        success_ik = torch.all(result.success.reshape(batch_size, num_frames), dim=-1)
        qpos = result.solution.reshape(batch_size * num_frames, -1)
        qpos_traj = qpos.reshape(batch_size, num_frames, -1)
        
        # check error
        ee_translation_solved, ee_rotation_solved = self.cal_end_effector_pose(qpos)
        error_translation = compare_translation(
            ee_translation_traj.reshape(-1, 3),
            ee_translation_solved)
        error_translation_traj = error_translation.reshape(batch_size, num_frames)
        error_rotation = compare_rotation(
            quaternion_to_matrix(ee_quaternion_traj.reshape(-1, 4)), 
            ee_rotation_solved)
        error_rotation_traj = error_rotation.reshape(batch_size, num_frames)
        success_trans = torch.all(error_translation_traj < self._config.error_threshold_translation, dim=-1)
        success_rot = torch.all(error_rotation_traj < self._config.error_threshold_rotation, dim=-1)
        
        # check success
        success = success_ik & success_trans & success_rot
        
        return qpos_traj, success
    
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
    
    def cal_end_effector_pose(
        self, 
        qpos: torch.Tensor, 
    ):
        """
        calculate end effector pose
        
        Args:
        - qpos: torch.Tensor[batch_size, num_joints], qpos of the robot model
        
        Returns:
        - ee_translation: torch.Tensor[batch_size, 3], end effector translation
        - ee_rotation: torch.Tensor[batch_size, 3, 3], end effector rotation
        """
        
        link_translations, link_rotations = self._robot_model.forward_kinematics(qpos_dict={
            joint: qpos[:, i] for i, joint in enumerate(self._config.robot_config.joint_names)})
        ee_translation = link_translations[self._config.ee_link]
        ee_rotation = link_rotations[self._config.ee_link]
        
        return ee_translation, ee_rotation
    
    def interpolate_end_effector_pose(
        self, 
        ee_translation_start: torch.Tensor, 
        ee_quaternion_start: torch.Tensor, 
        ee_translation_end: torch.Tensor, 
        ee_quaternion_end: torch.Tensor, 
        num_frames: int,
    ):
        """
        interpolate end effector pose
        
        Args:
        - ee_translation_start: torch.Tensor[batch_size, 3], start end effector translation
        - ee_quaternion_start: torch.Tensor[batch_size, 4], start end effector quaternion
        - ee_translation_end: torch.Tensor[batch_size, 3], end end effector translation
        - ee_quaternion_end: torch.Tensor[batch_size, 4], end end effector quaternion
        - num_frames: int, number of frames
        
        Returns:
        - ee_translation_traj: torch.Tensor[batch_size, num_frames, 3], end effector translation trajectory
        - ee_quaternion_traj: torch.Tensor[batch_size, num_frames, 4], end effector quaternion trajectory
        """
        
        batch_size = ee_translation_start.size(0)
        
        ee_translation_traj = torch.zeros([ee_translation_start.size(0), num_frames, 3], 
            dtype=torch.float32, device=ee_translation_start.device)
        ee_quaternion_traj = torch.zeros([ee_translation_start.size(0), num_frames, 4],
            dtype=torch.float32, device=ee_translation_start.device)
        
        if self._config.interpolation == 'sigmoid':
            sigmoid_slope = self._config.min_sigmoid_slope + \
                (self._config.max_sigmoid_slope - self._config.min_sigmoid_slope) \
                * torch.rand([batch_size], dtype=torch.float32, device=ee_translation_start.device)
        
        for i in range(0, num_frames):
            val = i / (num_frames - 1)
            if self._config.interpolation == 'linear':
                weight = val
            elif self._config.interpolation == 'accel':
                weight = val * val
            elif self._config.interpolation == 'sigmoid':
                weight = 1 / (1 + torch.exp(-sigmoid_slope * (val - 0.5)))
            ee_translation_traj[:, i] = torch.lerp(ee_translation_start, ee_translation_end, 
                weight.unsqueeze(1) if type(weight) == torch.Tensor else weight)
            ee_quaternion_traj[:, i] = slerp(ee_quaternion_start, ee_quaternion_end, weight)
        
        return ee_translation_traj, ee_quaternion_traj
