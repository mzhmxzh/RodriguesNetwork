import torch
from . import _C


def rodrigues_transform_multi(
    link_features: torch.Tensor,
    joint_features: torch.Tensor, 
    kernel: torch.Tensor,
    use_pytorch: bool = False,
):
    """
    Learnable Rodrigues Transform for multiple joints.
    
    Args:
    - link_features: [batch_size, dof, input_dim, 4, 4]
    - joint_features: [batch_size, dof, joint_dim]
    - kernel: [dof, output_dim, input_dim, 2 * joint_dim, 4, 4]
    - use_pytorch: bool, whether to use pytorch implementation
    
    Returns:
    - output_features: [batch_size, dof, output_dim, 4, 4]
    """
    if not use_pytorch:
        return _RodriguesTransformMulti.apply(link_features, joint_features, kernel)
    else:
        joint_dim = joint_features.shape[2]
        rk = kernel[:, :, :, :joint_dim]
        lk = kernel[:, :, :, joint_dim:]
        joint_features = joint_features[:, :, None, None, :, None, None]
        rfeature_transform_matrix = (rk * joint_features).sum(dim=4)
        lfeature_transform_matrix = (lk * joint_features).sum(dim=4)
        rtransformed_features = torch.einsum('bdipq,bdoiqr->bdopr', 
            link_features, rfeature_transform_matrix)
        ltransformed_features = torch.einsum('bdoipq,bdiqr->bdopr',
            lfeature_transform_matrix, link_features)
        output_features = rtransformed_features + ltransformed_features
        return output_features


class _RodriguesTransformMulti(torch.autograd.Function):
    @staticmethod
    def forward(ctx, link_features, joint_features, kernel):
        if not link_features.is_contiguous():
            link_features = link_features.contiguous()
        if not joint_features.is_contiguous():
            joint_features = joint_features.contiguous()
        if not kernel.is_contiguous():
            kernel = kernel.contiguous()
        output_features = torch.empty_like(link_features)
        _C.rodrigues_transform_multi_forward_cuda(
            link_features, joint_features, kernel, output_features)
        ctx.save_for_backward(link_features, joint_features, kernel, output_features)
        return output_features

    @staticmethod
    def backward(ctx, grad_output_features):
        link_features, joint_features, kernel, output_features = ctx.saved_tensors
        grad_link_features = torch.empty_like(link_features)
        grad_joint_features = torch.empty_like(joint_features)
        grad_kernel = torch.zeros_like(kernel)
        _C.rodrigues_transform_multi_backward_cuda(
            link_features, joint_features, kernel, output_features, 
            grad_link_features, grad_joint_features, grad_kernel, grad_output_features)
        return grad_link_features, grad_joint_features, grad_kernel


def rodrigues_transform_quat(
    input_features: torch.Tensor, 
    qpos: torch.Tensor,
    kernel: torch.Tensor,
    use_pytorch: bool = False,
):
    """
    Learnable Rodrigues Transform for quaternions.
    
    Args:
    - input_features: [batch_size, dof, input_dim, 4, 4]
    - qpos: [batch_size, dof, 4], quaternions, wxyz
    - kernel: [dof, output_dim, input_dim, 30, 16], rbias, rtransform, lbias, ltransform
    - use_pytorch: bool, whether to use pytorch implementation
    
    Returns:
    - output_features: [batch_size, dof, output_dim, 4, 4]
    """
    
    if not use_pytorch:
        raise NotImplementedError
    else:
        batch_size, dof, input_dim = input_features.shape[:3]
        output_dim = kernel.shape[1]
        qpos2 = torch.empty(batch_size, dof, 10, device=qpos.device)
        qpos2[:, :, :4] = qpos * qpos
        qpos2[:, :, 4] = qpos[:, :, 0] * qpos[:, :, 1]
        qpos2[:, :, 5] = qpos[:, :, 0] * qpos[:, :, 2]
        qpos2[:, :, 6] = qpos[:, :, 0] * qpos[:, :, 3]
        qpos2[:, :, 7] = qpos[:, :, 1] * qpos[:, :, 2]
        qpos2[:, :, 8] = qpos[:, :, 1] * qpos[:, :, 3]
        qpos2[:, :, 9] = qpos[:, :, 2] * qpos[:, :, 3]
        qpos12 = torch.concatenate([qpos, qpos2], dim=2)
        kernel = kernel.reshape(dof, output_dim, input_dim, 30, 16)
        rk_bias, rk_transform = kernel[:, :, :, 0], kernel[:, :, :, 1:15]
        lk_bias, lk_transform = kernel[:, :, :, 15], kernel[:, :, :, 16:30]
        rfeature_transform_matrix = rk_bias + torch.einsum(
            'bdp,doipq->bdoiq', qpos12, rk_transform)
        rfeature_transform_matrix = rfeature_transform_matrix.reshape(
            batch_size, dof, output_dim, input_dim, 4, 4)
        lfeature_transform_matrix = lk_bias + torch.einsum(
            'bdp,doipq->bdoiq', qpos12, lk_transform)
        lfeature_transform_matrix = lfeature_transform_matrix.reshape(
            batch_size, dof, output_dim, input_dim, 4, 4)
        rtransformed_features = torch.einsum('bdipq,bdoiqr->bdopr',
            input_features, rfeature_transform_matrix)
        ltransformed_features = torch.einsum('bdoipq,bdiqr->bdopr',
            lfeature_transform_matrix, input_features)
        output_features = rtransformed_features + ltransformed_features
        return output_features
