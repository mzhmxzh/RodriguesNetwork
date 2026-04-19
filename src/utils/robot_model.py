import os
from collections import OrderedDict
import numpy as np
import transforms3d
import trimesh as tm
import torch

from urdf_parser_py.urdf import Robot, Box, Mesh, Cylinder
import pytorch3d.transforms
import plotly.graph_objects as go

from curobo.types.base import TensorDeviceType
from curobo.types.math import Pose
from curobo.types.robot import RobotConfig
from curobo.util_file import load_yaml
from curobo.wrap.reacher.ik_solver import IKSolver, IKSolverConfig

from src.utils.config import load_config, DotDict
from src.utils.util import proper_svd


class RobotModel:
    """
    class to load robot model from urdf and compute forward kinematics
    """
    
    def __init__(
        self, 
        config: DotDict, 
    ):
        """
        Args:
        - config: DotDict, config for robot model
        """
        
        # load config
        self._config = config
        
        # load urdf
        self._urdf_path: str = self._config.urdf_path
        self._robot = Robot.from_xml_file(self._config.urdf_path)
        
        # compute joint order
        self._compute_joint_order()
        
        # build articulation
        self._build_articulation()

        # build geometry
        self._build_geometry()
        
        # build ik solver
        if self._config.use_ik:
            self._build_ik_solver()
    
    def _compute_joint_order(self):
        """
        get joint order, use the dfs order, break ties by insertion order. \n
        joint_names: list, the order for parsing and forward kinematics
        """
        # get root link
        link_names = [link.name for link in self._robot.links]
        child_link_names = [joint.child for joint in self._robot.joints]
        self._root_link_name: str = list(set(link_names) - set(child_link_names))[0]
        # tree search
        self.joint_names: list[str] = []
        stack = list(reversed([joint for joint in self._robot.joints 
            if joint.parent == self._root_link_name]))
        while stack:
            # get the last item
            joint = stack[-1]
            self.joint_names.append(joint.name)
            stack = stack[:-1]
            # add children to the priority queue
            children = [child for child in self._robot.joints if child.parent == joint.child]
            stack += list(reversed(children))
    
    def _build_articulation(self):
        """
        build articulation from urdf. 
        parse joint tree, axis cross product matrix, origin transform
        """
        self._joints_parent: list[str] = []
        self._joints_child: list[str] = []
        self._joints_type: list[str] = []
        self.joints_upper: list[float] = []
        self.joints_lower: list[float] = []
        self._joints_axis: list[np.ndarray] = []            # joint axis, 3
        self._joints_axis_K: list[np.ndarray] = []          # cross product matrix, 3x3
        self._joints_rotation: list[np.ndarray] = []        # rotation matrix, 3x3
        self._joints_translation: list[np.ndarray] = []     # translation, 3
        for joint_name in self.joint_names:
            joint = [joint for joint in self._robot.joints if joint.name == joint_name][0]
            # joint information
            self._joints_parent.append(joint.parent)
            self._joints_child.append(joint.child)
            self._joints_type.append(joint.type)
            self.joints_upper.append(joint.limit.upper)
            self.joints_lower.append(joint.limit.lower)
            # joint axis cross product matrix 
            if joint.type == 'revolute':
                eye = np.eye(3, dtype=np.float32)
                axis = np.array(joint.axis, dtype=np.float32)
                self._joints_axis.append(axis)
                self._joints_axis_K.append(np.cross(eye, axis))
            else:
                self._joints_axis_K.append(None)
            # joint origin transform
            translation, rotation_matrix, _ = self._get_frame_transform(joint.origin)
            self._joints_translation.append(translation)
            self._joints_rotation.append(rotation_matrix)
        self.n_dofs: int = len([joint_type for joint_type in self._joints_type 
            if joint_type != 'fixed'])
    
    def _build_geometry(self):
        """
        build geometry from urdf.
        load collision and visual meshes. 
        """
        self._geometry: OrderedDict[str, dict] = OrderedDict()
        base_path = os.path.dirname(os.path.dirname(os.path.dirname(self._urdf_path)))
        for link in sorted(self._robot.links, key=lambda link: link.name):
            if link.visual is None and link.collision is None:
                continue
            link_name = link.name
            self._geometry[link_name] = {}
            # load collision meshes
            collision_mesh = tm.Trimesh()
            self._geometry[link_name]['boxes'] = []
            self._geometry[link_name]['capsules'] = []
            for collision in link.collisions:
                if type(collision.geometry) == Box:
                    translation, rotation, transform = self._get_frame_transform(collision.origin)
                    size = np.array(collision.geometry.size, dtype=np.float32)
                    box_mesh = tm.primitives.Box(size, transform)
                    collision_mesh += box_mesh
                    self._geometry[link_name]['boxes'].append({
                        'translation': translation, 
                        'rotation': rotation, 
                        'size': size / 2, 
                    })
                elif type(collision.geometry) == Cylinder:
                    # interpret cylinder as capsule since urdf-parser does not support capsule
                    translation, rotation, transform = self._get_frame_transform(collision.origin)
                    radius = collision.geometry.radius
                    height = collision.geometry.length
                    capsule_mesh = tm.primitives.Capsule(radius, height, transform)
                    collision_mesh += capsule_mesh
                    self._geometry[link_name]['capsules'].append({
                        'translation': translation, 
                        'rotation': rotation, 
                        'radius': radius, 
                        'height': height, 
                    })
                elif type(collision.geometry) == Mesh:
                    filename = os.path.join(base_path, collision.geometry.filename[10:])
                    collision_mesh += tm.load_mesh(filename)
                else:
                    raise ValueError(f'Unsupported geometry type: {type(collision.geometry)}')
            self._geometry[link_name].update({
                'collision_vertices': collision_mesh.vertices,
                'collision_faces': collision_mesh.faces,
            })
            # load visual mesh
            visual = link.visual
            scale = getattr(visual.geometry, 'scale', [1, 1, 1])
            scale = [1, 1, 1] if scale is None else scale
            transform = self._get_frame_transform(visual.origin)[2]
            filename = os.path.join(base_path, visual.geometry.filename[10:])
            visual_mesh = tm.load(
                filename, force='mesh').apply_scale(scale).apply_transform(transform)
            self._geometry[link_name].update({
                'visual_vertices': visual_mesh.vertices,
                'visual_faces': visual_mesh.faces,
            })
    
    def _build_ik_solver(self):
        tensor_args = TensorDeviceType()
        config_file = load_yaml(self._config.curobo_config_path)['robot_cfg']
        config_file['kinematics']['external_asset_path'] = os.path.realpath('.')
        robot_cfg = RobotConfig.from_dict(config_file, tensor_args)
        
        ik_config = IKSolverConfig.load_from_robot_config(
            robot_cfg,
            None,
            rotation_threshold=0.05,
            position_threshold=0.0001,
            num_seeds=20,
            self_collision_check=False,
            self_collision_opt=False,
            tensor_args=tensor_args,
            use_cuda_graph=True,
        )
        self._ik_solver = IKSolver(ik_config)
    
    @staticmethod
    def _get_frame_transform(frame):
        """
        extract translation, rotation matrix, and transform from frame
        """
        translation = getattr(frame, 'xyz', [0, 0, 0])
        translation = np.array(translation, dtype=np.float32)
        rotation_euler = getattr(frame, 'rpy', [0, 0, 0])
        rotation_matrix = transforms3d.euler.euler2mat(*rotation_euler, 'sxyz')
        rotation_matrix = rotation_matrix.astype(np.float32)
        transform = np.eye(4, dtype=np.float32)
        transform[:3, :3] = rotation_matrix
        transform[:3, 3] = translation
        return translation, rotation_matrix, transform
    
    def get_default_joint_indices(self):
        """
        get default joint indices, use the order in joint_names, 
        ignore fixed joints
        Returns:
        - joint_indices: dict, joint name -> qpos index
        """
        joint_order_movable = [joint_name for joint_name in self.joint_names
            if self._joints_type[self.joint_names.index(joint_name)] != 'fixed']
        joint_indices = {joint_name: i for i, joint_name in enumerate(joint_order_movable)}
        return joint_indices
    
    def forward_kinematics(
        self, 
        qpos_dict: dict,
    ):
        """
        compute forward kinematics
        
        Args:
        - qpos_dict: dict[str, torch.Tensor[batch_size]], joint_name -> qpos
        
        Returns:
        - link_translations: dict[str, torch.Tensor[batch_size, 3]], link name -> translation
        - link_rotations: dict[str, torch.Tensor[batch_size, 3, 3]], link name -> rotation
        """
        
        device = qpos_dict[self.joint_names[0]].device
        batch_size = qpos_dict[self.joint_names[0]].shape[0]
        assert all([qpos_dict[joint_name].shape[0] == batch_size for joint_name in qpos_dict])
        assert all([qpos_dict[joint_name].device == device for joint_name in qpos_dict])
        
        # forward kinematics
        
        link_translations = {}
        link_rotations = {}
        link_translations[self._root_link_name] = torch.zeros([batch_size, 3], 
            dtype=torch.float32, device=device)
        link_rotations[self._root_link_name] = torch.eye(3, 
            dtype=torch.float32, device=device).expand(batch_size, 3, 3).contiguous()
        
        for joint_num, joint_name in enumerate(self.joint_names):
            child_name = self._joints_child[joint_num]
            parent_name = self._joints_parent[joint_num]
            joint_type = self._joints_type[joint_num]
            # get parent transform
            parent_translation = link_translations[parent_name]
            parent_rotation = link_rotations[parent_name]
            # compute joint transform
            joint_translation = torch.from_numpy(self._joints_translation[joint_num]).to(device)
            joint_rotation = torch.from_numpy(self._joints_rotation[joint_num]).to(device)
            if joint_type == 'revolute':
                angle = qpos_dict[joint_name].reshape(-1, 1, 1)
                K = torch.from_numpy(self._joints_axis_K[joint_num]).to(device)
                eye = torch.eye(3, dtype=torch.float32, device=device)
                # Rodrigues' formula
                axis_rotation = eye + torch.sin(angle) * K + (1 - torch.cos(angle)) * K @ K
                joint_rotation = joint_rotation @ axis_rotation
            # compute child transform
            child_translation = parent_rotation @ joint_translation + parent_translation
            child_rotation = parent_rotation @ joint_rotation
            link_translations[child_name] = child_translation
            link_rotations[child_name] = child_rotation
        
        return link_translations, link_rotations
    
    def inverse_kinematics(
        self,
        ee_position: torch.Tensor,
        ee_quaternion: torch.Tensor,
    ):
        """
        compute inverse kinematics
        
        Args:
        - ee_position: torch.Tensor[batch_size, 3], end effector position
        - ee_quaternion: torch.Tensor[batch_size, 4], end effector quaternion
        
        Returns:
        - qpos: torch.Tensor[batch_size, num_joints], joint positions
        """
        return self._ik_solver.solve_batch(Pose(ee_position, ee_quaternion))

    def clamp_qpos(
        self, 
        qpos_dict: dict,
    ):
        """
        clamp qpos to joint limits, inplace
        
        Args:
        - qpos_dict: dict[str, torch.Tensor[batch_size]], joint_name -> qpos
        """
        for joint_index, joint_name in enumerate(self.joint_names):
            lower = self.joints_lower[joint_index]
            upper = self.joints_upper[joint_index]
            qpos_dict[joint_name] = torch.clamp(qpos_dict[joint_name], lower, upper)
    
    @property
    def link_names(self):
        """
        get link names
        """
        return list(self._geometry.keys())
    
    def get_link_mesh(self, link_name: str, mesh_type: str):
        """
        get link mesh
        
        Args:
        - link_name: str, link name
        - mesh_type: str, 'collision' or 'visual'
        
        Returns:
        - vertices: torch.Tensor, vertices, [n_vertices, 3]
        - faces: torch.Tensor, faces, [n_faces, 3]
        """
        vertices = torch.from_numpy(self._geometry[link_name][f'{mesh_type}_vertices'])
        faces = torch.from_numpy(self._geometry[link_name][f'{mesh_type}_faces'])
        return vertices, faces

    def get_plotly_data(
        self, 
        global_translation: np.ndarray, 
        global_rotation: np.ndarray, 
        local_translations: dict, 
        local_rotations: dict, 
        mesh_type: str = 'visual',
        color: str = 'lightblue',
        opacity: float = .5,
    ):
        """
        get robot plotly data
        
        Args:
        - global_translation: np.ndarray[3]
        - global_rotation: np.ndarray[3, 3]
        - local_translations: dict[str, np.ndarray[3]]
        - local_rotations: dict[str, np.ndarray[3, 3]]
        - mesh_type: str
        - color: str
        - opacity: float
        """
        plotly_data = []
        global_transform = transforms3d.affines.compose(
            T=global_translation,
            R=global_rotation,
            Z=np.ones(3),
        )
        for link_name in self.link_names:
            local_translation = local_translations[link_name]
            local_rotation = local_rotations[link_name]
            local_transform = transforms3d.affines.compose(
                T=local_translation,
                R=local_rotation,
                Z=np.ones(3),
            )
            link_transform = global_transform @ local_transform
            vertices, faces = self.get_link_mesh(link_name, mesh_type)
            vertices = vertices @ link_transform[:3, :3].T + link_transform[:3, 3]
            link_plotly = go.Mesh3d(
                x=vertices[:, 0],
                y=vertices[:, 1],
                z=vertices[:, 2],
                i=faces[:, 0],
                j=faces[:, 1],
                k=faces[:, 2],
                name=link_name,
                opacity=opacity,
                color=color,
            )
            plotly_data.append(link_plotly)
        return plotly_data
    
    def link_pose_to_qpos(
        self, 
        link_translations: dict,
        link_rotations: dict,
    ):
        """
        convert link poses to qpos
        
        Args:
        - link_translations: dict[str, torch.Tensor[batch_size, 3]], link name -> translation
        - link_rotations: dict[str, torch.Tensor[batch_size, 3, 3]], link name -> rotation
        Returns:
        - qpos_dict: dict[str, torch.Tensor[batch_size]], joint_name -> qpos
        """
        device = link_translations[self.link_names[0]].device
        batch_size = link_translations[self.link_names[0]].shape[0]
        link_transforms = {}
        for link_name in self.link_names:
            link_transforms[link_name] = torch.eye(
                4, dtype=torch.float32, device=device).unsqueeze(0).expand(batch_size, 4, 4)
            link_transforms[link_name][:, :3, :3] = proper_svd(link_rotations[link_name])
            link_transforms[link_name][:, :3, 3] = link_translations[link_name]
        qpos_dict = {}
        for joint_num, joint_name in enumerate(self.joint_names):
            joint_type = self._joints_type[joint_num]
            if joint_type == 'revolute':
                parent_name = self._joints_parent[joint_num]
                child_name = self._joints_child[joint_num]
                joint_transform = torch.eye(4, dtype=torch.float32, device=device)
                joint_transform[:3, 3] = torch.tensor(
                    self._joints_translation[joint_num], dtype=torch.float32, device=device)
                joint_transform[:3, :3] = torch.tensor(
                    self._joints_rotation[joint_num], dtype=torch.float32, device=device)
                parent_transform = link_transforms[parent_name]
                child_transform = link_transforms[child_name]
                # forward process: child = parent @ joint @ R(axis, theta)
                # backward process: R(axis, theta) = joint.inv @ parent.inv @ child
                R = joint_transform.inverse() @ parent_transform.inverse() @ child_transform
                rotation_matrix = R[:, :3, :3]
                axis_angle = pytorch3d.transforms.matrix_to_axis_angle(rotation_matrix)
                angle = axis_angle.norm(dim=-1)
                axis = axis_angle / angle.unsqueeze(-1)
                joint_axis = torch.tensor(
                    self._joints_axis[joint_num], dtype=torch.float32, device=device)
                flipped = torch.einsum('bj,j->b', axis, joint_axis) < 0
                qpos_dict[joint_name] = torch.where(flipped, -angle, angle)
        return qpos_dict


if __name__ == '__main__':
    robot_name = 'leap_hand'
    robot_config_path = os.path.join('configs/robots', f'{robot_name}.yaml')
    robot_config = load_config(robot_config_path)
    robot_model = RobotModel(config=robot_config)
    print(f'joint names: {robot_model.joint_names}')
    print(f'link names: {robot_model.link_names}')
