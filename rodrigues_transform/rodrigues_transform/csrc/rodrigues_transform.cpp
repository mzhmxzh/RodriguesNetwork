#include <ATen/ATen.h>
#include <cstdio>
#include "check.h"

using namespace at::indexing;

namespace rodrigues_transform {

#ifdef WITH_CUDA

void rodrigues_transform_multi_forward_cuda_impl(
  at::Tensor link_features,
  at::Tensor joint_features,
  at::Tensor kernel,
  at::Tensor output_features);

void rodrigues_transform_multi_backward_cuda_impl(
  at::Tensor link_features,
  at::Tensor joint_features,
  at::Tensor kernel,
  at::Tensor output_features,
  at::Tensor grad_link_features,
  at::Tensor grad_joint_features,
  at::Tensor grad_kernel,
  at::Tensor grad_output_features);


#endif // WITH_CUDA


void rodrigues_transform_multi_forward_cuda(
  at::Tensor link_features,       // [batch_size, dof, input_dim, 4, 4]
  at::Tensor joint_features,      // [batch_size, dof, joint_dim]
  at::Tensor kernel,              // [dof, output_dim, input_dim, 2 * joint_dim, 4, 4]
  at::Tensor output_features      // [batch_size, dof, output_dim, 4, 4]
) {
  CHECK_CUDA(link_features);
  CHECK_CUDA(joint_features);
  CHECK_CUDA(kernel);
  CHECK_CUDA(output_features);
  CHECK_CONTIGUOUS(link_features);
  CHECK_CONTIGUOUS(joint_features);
  CHECK_CONTIGUOUS(kernel);
  CHECK_CONTIGUOUS(output_features);
  const int batch_size = link_features.size(0);
  const int dof = link_features.size(1);
  const int input_dim = link_features.size(2);
  const int output_dim = kernel.size(1);
  const int joint_dim = joint_features.size(2);
  CHECK_SIZES(link_features, batch_size, dof, input_dim, 4, 4);
  CHECK_SIZES(joint_features, batch_size, dof, joint_dim);
  CHECK_SIZES(kernel, dof, output_dim, input_dim, 2 * joint_dim, 4, 4);
  CHECK_SIZES(output_features, batch_size, dof, output_dim, 4, 4);
#ifdef WITH_CUDA
  rodrigues_transform_multi_forward_cuda_impl(
    link_features, joint_features, kernel, output_features);
#else
  AT_ERROR("rodrigues_transform not built with CUDA");
#endif
}

void rodrigues_transform_multi_backward_cuda(
  at::Tensor link_features,       // [batch_size, dof, input_dim, 4, 4]
  at::Tensor joint_features,      // [batch_size, dof, joint_dim]
  at::Tensor kernel,              // [dof, output_dim, input_dim, 2 * joint_dim, 4, 4]
  at::Tensor output_features,     // [batch_size, dof, output_dim, 4, 4]
  at::Tensor grad_link_features,  // [batch_size, dof, input_dim, 4, 4]
  at::Tensor grad_joint_features, // [batch_size, dof, joint_dim]
  at::Tensor grad_kernel,         // [dof, output_dim, input_dim, 2 * joint_dim, 4, 4]
  at::Tensor grad_output_features // [batch_size, dof, output_dim, 4, 4]
) {
  CHECK_CUDA(link_features);
  CHECK_CUDA(joint_features);
  CHECK_CUDA(kernel);
  CHECK_CUDA(output_features);
  CHECK_CUDA(grad_link_features);
  CHECK_CUDA(grad_joint_features);
  CHECK_CUDA(grad_kernel);
  CHECK_CUDA(grad_output_features);
  CHECK_CONTIGUOUS(link_features);
  CHECK_CONTIGUOUS(joint_features);
  CHECK_CONTIGUOUS(kernel);
  CHECK_CONTIGUOUS(output_features);
  CHECK_CONTIGUOUS(grad_link_features);
  CHECK_CONTIGUOUS(grad_joint_features);
  CHECK_CONTIGUOUS(grad_kernel);
  CHECK_CONTIGUOUS(grad_output_features);
  const int batch_size = link_features.size(0);
  const int dof = link_features.size(1);
  const int input_dim = link_features.size(2);
  const int output_dim = kernel.size(1);
  const int joint_dim = joint_features.size(2);
  CHECK_SIZES(link_features, batch_size, dof, input_dim, 4, 4);
  CHECK_SIZES(joint_features, batch_size, dof, joint_dim);
  CHECK_SIZES(kernel, dof, output_dim, input_dim, 2 * joint_dim, 4, 4);
  CHECK_SIZES(output_features, batch_size, dof, output_dim, 4, 4);
  CHECK_SIZES(grad_link_features, batch_size, dof, input_dim, 4, 4);
  CHECK_SIZES(grad_joint_features, batch_size, dof, joint_dim);
  CHECK_SIZES(grad_kernel, dof, output_dim, input_dim, 2 * joint_dim, 4, 4);
  CHECK_SIZES(grad_output_features, batch_size, dof, output_dim, 4, 4);
#ifdef WITH_CUDA
  rodrigues_transform_multi_backward_cuda_impl(
    link_features, joint_features, kernel, output_features,
    grad_link_features, grad_joint_features, grad_kernel, grad_output_features);
#else
  AT_ERROR("rodrigues_transform not built with CUDA");
#endif
}

};  // namespace rodrigues_transform
