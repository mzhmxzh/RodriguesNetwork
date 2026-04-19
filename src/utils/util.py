import torch


def slerp(
    low: torch.Tensor, 
    high: torch.Tensor, 
    val: torch.Tensor, 
    ):
    """
    Spherical linear interpolation
    
    Args:
    - low: torch.Tensor[batch_size, 4], low value
    - high: torch.Tensor[batch_size, 4], high value
    - val: torch.Tensor[batch_size], interpolation value
    
    Returns:
    - res: torch.Tensor[batch_size, 4], interpolated value
    """
    omega = torch.acos((low * high).sum(1))
    so = torch.sin(omega)
    res = (torch.sin((1.0 - val) * omega) / so).unsqueeze(1) * low + (torch.sin(val * omega) / so).unsqueeze(1) * high
    return res


def proper_svd(rot: torch.Tensor):
    """
    compute proper svd of rotation matrix
    rot: (B, 3, 3)
    return rotation matrix (B, 3, 3) with det = 1
    """
    u, s, v = torch.svd(rot.double())
    with torch.no_grad():
        sign = torch.sign(torch.det(torch.einsum('bij,bkj->bik', u, v)))
        diag = torch.stack([torch.ones_like(s[:, 0]), torch.ones_like(s[:, 1]), sign], dim=-1)
        diag = torch.diag_embed(diag)
    return torch.einsum('bij,bjk,blk->bil', u, diag, v).to(rot.dtype)


def get_parent_lists(robot_config):
    """
    compute parent link index for each joint and parent joint index for each joint
    
    Args:
    - config: DotDict, configuration object
    
    Returns:
    - link_parent: list, parent joint index for each link
    - joint_parent: list, parent link index for each joint
    """
    
    link_parent = []
    for link_name in robot_config.link_names:
        parent_joint_name = robot_config.link_parent_dict[link_name]
        if not parent_joint_name in robot_config.joint_names:
            link_parent.append(-1)
            continue
        parent_joint_index = robot_config.joint_names.index(parent_joint_name)
        link_parent.append(parent_joint_index)
    
    joint_parent = []
    for joint_name in robot_config.joint_names:
        parent_link_name = robot_config.joint_parent_dict[joint_name]
        parent_link_index = robot_config.link_names.index(parent_link_name)
        joint_parent.append(parent_link_index)
    
    return link_parent, joint_parent

@torch.jit.script
def fast_bmm(a, b):
    return (
        a.unsqueeze(-1)
        * b.unsqueeze(-3)
    ).sum(dim=-2)

class WithPlaceHolder:
    def __init__(self):
        pass
    
    def __enter__(self):
        pass

    def __exit__(self, *args):
        pass

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
