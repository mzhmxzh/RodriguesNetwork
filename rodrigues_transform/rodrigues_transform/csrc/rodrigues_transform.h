#include <ATen/ATen.h>

namespace rodrigues_transform {

void rodrigues_transform_multi_forward_cuda(
  at::Tensor link_features,
  at::Tensor joint_features,
  at::Tensor kernel,
  at::Tensor output_features);

void rodrigues_transform_multi_backward_cuda(
  at::Tensor link_features,
  at::Tensor joint_features,
  at::Tensor kernel,
  at::Tensor output_features,
  at::Tensor grad_link_features,
  at::Tensor grad_joint_features,
  at::Tensor grad_kernel,
  at::Tensor grad_output_features);

};
