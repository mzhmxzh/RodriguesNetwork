#include <math.h>
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <THC/THCAtomics.cuh>
#include "utils.h"

#define PRIVATE_CASE_TYPE_AND_VAL(ENUM_TYPE, TYPE, TYPE_NAME, VAL, ...) \
  case ENUM_TYPE: { \
    using TYPE_NAME = TYPE; \
    const int num_threads = VAL; \
    return __VA_ARGS__(); \
  }


#define DISPATCH_INPUT_TYPES(TYPE, TYPE_NAME, SCOPE_NAME, ...) \
  [&] { \
    switch(TYPE) \
    { \
      PRIVATE_CASE_TYPE_AND_VAL(at::ScalarType::Float, float, TYPE_NAME, 1024, __VA_ARGS__) \
      PRIVATE_CASE_TYPE_AND_VAL(at::ScalarType::Double, double, TYPE_NAME, 512, __VA_ARGS__) \
      default: \
        AT_ERROR(#SCOPE_NAME, " not implemented for '", toString(TYPE), "'"); \
    } \
  }()


namespace rodrigues_transform {

struct mat44 {
  float data[4][4];
  __device__ __forceinline__ float* operator[] (const size_t i) {
    return data[i];
  }
  __device__ __forceinline__ const float* operator[] (const size_t i) const {
    return data[i];
  }

  __device__ __forceinline__ mat44& operator+=(const mat44& a) {
    for (int i = 0; i < 4; i++) {
      for (int j = 0; j < 4; j++) {
        data[i][j] += a[i][j];
      }
    }
    return *this;
  }

};

__device__ __forceinline__ void clear(mat44& a) {
  for (int i = 0; i < 4; i++) {
    for (int j = 0; j < 4; j++) {
      a[i][j] = 0;
    }
  }
}

__device__ __forceinline__ mat44 operator*(const mat44& a, const mat44& b) {
  mat44 c;
  for (int i = 0; i < 4; i++) {
    for (int j = 0; j < 4; j++) {
      c[i][j] = 0;
      for (int k = 0; k < 4; k++) {
        c[i][j] += a[i][k] * b[k][j];
      }
    }
  }
  return c;
}

__device__ __forceinline__ mat44 operator+(const mat44& a, const mat44& b) {
  mat44 c;
  for (int i = 0; i < 4; i++) {
    for (int j = 0; j < 4; j++) {
      c[i][j] = a[i][j] + b[i][j];
    }
  }
  return c;
}

__device__ __forceinline__ mat44 operator*(const mat44& a, float b) {
  mat44 c;
  for (int i = 0; i < 4; i++) {
    for (int j = 0; j < 4; j++) {
      c[i][j] = a[i][j] * b;
    }
  }
  return c;
}

__device__ __forceinline__ mat44 scalar_mul(const mat44& a, const mat44& b) {
  mat44 c;
  for (int i = 0; i < 4; i++) {
    for (int j = 0; j < 4; j++) {
      c[i][j] = a[i][j] * b[i][j];
    }
  }
  return c;
}

__device__ __forceinline__ float sum(const mat44& a) {
  float s = 0;
  for (int i = 0; i < 4; i++) {
    for (int j = 0; j < 4; j++) {
      s += a[i][j];
    }
  }
  return s;
}

__device__ __forceinline__ mat44 transpose(const mat44& a) {
  mat44 b;
  for (int i = 0; i < 4; i++) {
    for (int j = 0; j < 4; j++) {
      b[i][j] = a[j][i];
    }
  }
  return b;
}

__device__ __forceinline__ void atomicAdd(mat44* addr, const mat44& val) {
  for (int i = 0; i < 4; i++) {
    for (int j = 0; j < 4; j++) {
      ::atomicAdd(&(addr->data[i][j]), val.data[i][j]);
    }
  }
}

__device__ __forceinline__ void load_data(float* data, const float* src, size_t size) {
  __syncthreads();
  for (int i = threadIdx.x; i < size; i += blockDim.x) {
    data[i] = src[i];
  }
  __syncthreads();
}

__device__ __forceinline__ void zero_data(float* data, size_t size) {
  __syncthreads();
  for (int i = threadIdx.x; i < size; i += blockDim.x) {
    data[i] = 0;
  }
  __syncthreads();
}

__device__ __forceinline__ void accumulate_data(float* data, const float* src, size_t size) {
  __syncthreads();
  for (int i = threadIdx.x; i < size; i += blockDim.x) {
    ::atomicAdd(data + i, src[i]);
  }
  __syncthreads();
}

template <unsigned int blockSize>
__device__ void warpReduce(volatile float sdata[], const unsigned int tid) {
    if (blockSize >= 64) sdata[tid] += sdata[tid + 32];
    if (blockSize >= 32) sdata[tid] += sdata[tid + 16];
    if (blockSize >= 16) sdata[tid] += sdata[tid + 8];
    if (blockSize >= 8) sdata[tid] += sdata[tid + 4];
    if (blockSize >= 4) sdata[tid] += sdata[tid + 2];
    if (blockSize >= 2) sdata[tid] += sdata[tid + 1];
}

template <unsigned int blockSize>
__device__ __forceinline__ float reduce_register(float val, float *sdata) {
  __syncthreads();
  int tid = threadIdx.x;
  sdata[tid] = val;
  __syncthreads();
  if (blockSize >= 1024) {if (tid < 512) {sdata[tid] += sdata[tid + 512];} __syncthreads();}
  if (blockSize >= 512) {if (tid < 256) {sdata[tid] += sdata[tid + 256];} __syncthreads();}
  if (blockSize >= 256) {if (tid < 128) {sdata[tid] += sdata[tid + 128];} __syncthreads();}
  if (blockSize >= 128) {if (tid < 64) {sdata[tid] += sdata[tid + 64];} __syncthreads();}
  if (tid < 32) warpReduce<blockSize>(sdata, tid);
  return sdata[0];
}

template <unsigned int blockSize>
__device__ __forceinline__ mat44 reduce_register(const mat44& val, float *sdata) {
  mat44 ans;
  for (int i = 0; i < 4; i++) {
    ans[i][0] = reduce_register<blockSize>(val[i][0], sdata);
    ans[i][1] = reduce_register<blockSize>(val[i][1], sdata);
    ans[i][2] = reduce_register<blockSize>(val[i][2], sdata);
    ans[i][3] = reduce_register<blockSize>(val[i][3], sdata);
  }
  return ans;
}


__global__ void rodrigues_transform_multi_forward_cuda_kernel(
  const mat44* link_features,         // [batch_size, dof, input_dim, 4, 4]
  const float* joint_features,        // [batch_size, dof, joint_dim]
  const mat44* kernel,                // [dof, output_dim, input_dim, 2 * joint_dim, 4, 4]
  const int batch_size,
  const int dof,
  const int output_dim,
  const int input_dim,
  const int joint_dim,
  mat44* output_features              // [batch_size, dof, output_dim, 4, 4]
) {
  mat44 rtransform_matrix, ltransform_matrix, input_feature, rtransformed_feature, ltransformed_feature, transformed_feature, output_feature;

  // guarantee that all threads in the block have the same d and o
  size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  size_t o = blockIdx.y;
  size_t d = blockIdx.z;

  for (size_t b = tid; b < batch_size; b += blockDim.x * gridDim.x) {
    // compute output_feature[b, d, o]
    clear(output_feature);
    for (int i = 0; i < input_dim; i++) {
      // learnable rodrigues transform
      clear(rtransform_matrix);
      for (int j = 0; j < joint_dim; j++) {
        // kernel[d, o, i, j]
        rtransform_matrix += kernel[
          d * output_dim * input_dim * 2 * joint_dim + \
          o * input_dim * 2 * joint_dim + \
          i * 2 * joint_dim + 
          j] * \
          joint_features[b * dof * joint_dim + d * joint_dim + j];
      }
      clear(ltransform_matrix);
      for (int j = 0; j < joint_dim; j++) {
        // kernel[d, o, i, joint_dim + j]
        ltransform_matrix += kernel[
          d * output_dim * input_dim * 2 * joint_dim + \
          o * input_dim * 2 * joint_dim + \
          i * 2 * joint_dim + \
          joint_dim + j] * \
          joint_features[b * dof * joint_dim + d * joint_dim + j];
      }
      // apply transform
      input_feature = link_features[b * dof * input_dim + d * input_dim + i];
      rtransformed_feature = input_feature * rtransform_matrix;
      ltransformed_feature = ltransform_matrix * input_feature;
      transformed_feature = rtransformed_feature + ltransformed_feature;
      // accumulate
      output_feature = output_feature + transformed_feature;
    }

    // store output_feature[b, d, o]
    output_features[b * dof * output_dim + d * output_dim + o] = output_feature;
  }
}

void rodrigues_transform_multi_forward_cuda_impl(
  at::Tensor link_features,
  at::Tensor joint_features,
  at::Tensor kernel,
  at::Tensor output_features
) {

  // get dimensions
  const int batch_size = link_features.size(0);
  const int dof = link_features.size(1);
  const int output_dim = kernel.size(1);
  const int input_dim = link_features.size(2);
  const int joint_dim = joint_features.size(2);

  // compute grid and block sizes
  int num_threads_x = 128;
  int num_blocks_x = (batch_size + num_threads_x - 1) / num_threads_x;
  dim3 num_threads(num_threads_x, 1, 1);
  dim3 num_blocks(num_blocks_x, output_dim, dof);

  // set device
  const at::cuda::OptionalCUDAGuard device_guard(at::device_of(link_features));

  // get pointers
  mat44* link_features_ptr = reinterpret_cast<mat44*>(link_features.data_ptr());
  float* joint_features_ptr = joint_features.data_ptr<float>();
  mat44* kernel_ptr = reinterpret_cast<mat44*>(kernel.data_ptr());
  mat44* output_features_ptr = reinterpret_cast<mat44*>(output_features.data_ptr());

  // launch kernel
  rodrigues_transform_multi_forward_cuda_kernel<<<num_blocks, num_threads>>>(
    link_features_ptr,
    joint_features_ptr,
    kernel_ptr,
    batch_size,
    dof,
    output_dim,
    input_dim,
    joint_dim,
    output_features_ptr
  );
  CUDA_CHECK(cudaGetLastError());
}


__global__ void rodrigues_transform_multi_backward_cuda_kernel(
  const mat44* link_features,         // [batch_size, dof, input_dim, 4, 4]
  const float* joint_features,        // [batch_size, dof, joint_dim]
  const mat44* kernel,                // [dof, output_dim, input_dim, 2 * joint_dim, 4, 4]
  const int batch_size,
  const int dof,
  const int output_dim,
  const int input_dim,
  const int joint_dim,
  const mat44* output_features,       // [batch_size, dof, output_dim, 4, 4]
  mat44* grad_link_features,          // [batch_size, dof, input_dim, 4, 4]
  float* grad_joint_features_buf,     // [input_dim, dof, joint_dim, batch_size]
  mat44* grad_kernel,                 // [dof, output_dim, input_dim, 2 * joint_dim, 4, 4]
  const mat44* grad_output_features   // [batch_size, dof, output_dim, 4, 4]
) {
  mat44 rtransform_matrix, ltransform_matrix, grad_output_feature, rtransformed_feature, ltransformed_feature, transformed_feature, grad_input_feature;

  // guarantee that all threads in the block have the same d and i
  size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  size_t i = blockIdx.y;
  size_t d = blockIdx.z;

  for (size_t b = tid; b < batch_size; b += blockDim.x * gridDim.x) {
    // input_features[b, d, i]
    mat44 input_feature = link_features[b * dof * input_dim + d * input_dim + i];
    // compute grad_input_feature[b, d, i]
    clear(grad_input_feature);
    for (int o = 0; o < output_dim; o++) {
      // grad_output_features[b, d, o]
      grad_output_feature = grad_output_features[b * dof * output_dim + d * output_dim + o];
      // learnable rodrigues transform
      clear(rtransform_matrix);
      clear(ltransform_matrix);
      for (int j = 0; j < joint_dim; j++) {
        // joint_features[b, d, j]
        float joint_feature = joint_features[b * dof * joint_dim + d * joint_dim + j];
        // kernel[d, o, i, j]
        mat44 rk = kernel[
          d * output_dim * input_dim * 2 * joint_dim + \
          o * input_dim * 2 * joint_dim + \
          i * 2 * joint_dim + \
          j];
        rtransform_matrix += rk * joint_feature;
        // kernel[d, o, i, joint_dim + j]
        mat44 lk = kernel[
          d * output_dim * input_dim * 2 * joint_dim + \
          o * input_dim * 2 * joint_dim + \
          i * 2 * joint_dim + \
          joint_dim + j];
        ltransform_matrix += lk * joint_feature;
        grad_joint_features_buf[
          i * dof * joint_dim * batch_size + \
          d * joint_dim * batch_size + \
          j * batch_size + \
          b] += sum(scalar_mul(input_feature * rk + lk * input_feature, grad_output_feature));
      }
      // apply transform
      rtransformed_feature = grad_output_feature * transpose(rtransform_matrix);
      ltransformed_feature = transpose(ltransform_matrix) * grad_output_feature;
      transformed_feature = rtransformed_feature + ltransformed_feature;
      grad_input_feature = grad_input_feature + transformed_feature;
    }

    // store grad_input_feature[b, d, i]
    grad_link_features[b * dof * input_dim + d * input_dim + i] = grad_input_feature;
  }
}

template <unsigned int blockSize>
__global__ void rodrigues_transform_multi_backward_kernel_kernel(
  const mat44* link_features,         // [batch_size, dof, input_dim, 4, 4]
  const float* joint_features,        // [batch_size, dof, joint_dim]
  const mat44* kernel,                // [dof, output_dim, input_dim, 2 * joint_dim, 4, 4]
  const int batch_size,
  const int dof,
  const int output_dim,
  const int input_dim,
  const int joint_dim,
  const mat44* output_features,       // [batch_size, dof, output_dim, 4, 4]
  mat44* grad_link_features,          // [batch_size, dof, input_dim, 4, 4]
  float* grad_joint_features,         // [batch_size, dof, joint_dim]
  mat44* grad_kernel_buf,             // [num_blocks, dof, output_dim, input_dim, 2 * joint_dim, 4, 4]
  const mat44* grad_output_features   // [batch_size, dof, output_dim, 4, 4]
) {
  extern __shared__ float reduction_buffer[blockSize];

  // guarantee that all threads in the block have the same d, o, i
  size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  size_t d = blockIdx.y / (output_dim * input_dim);
  size_t o = blockIdx.y % (output_dim * input_dim) / input_dim;
  size_t i = blockIdx.y % input_dim;

  // round up batch_size to the nearest multiple of blockSize
  size_t batch_size_rounded = (batch_size + blockSize - 1) / blockSize * blockSize;

  mat44 grad_kernel_value, rgrad, lgrad, rgrad_j, lgrad_j;
  float joint_feature;
  for (size_t b = tid; b < batch_size_rounded; b += blockDim.x * gridDim.x) {
    bool valid = b < batch_size;
    if (valid) {
      // input_features[b, d, i]
      mat44 input_feature = link_features[b * dof * input_dim + d * input_dim + i];
      mat44 input_feature_T = transpose(input_feature);
      // grad_output_features[b, d, o]
      mat44 grad_output_feature = grad_output_features[b * dof * output_dim + d * output_dim + o];
      // backward
      rgrad = input_feature_T * grad_output_feature;
      lgrad = grad_output_feature * input_feature_T;
    }
    // compute grad_kernel[d, o, i, j]
    for (size_t j = 0; j < joint_dim; j++) {
      if (valid) {
        // joint_features[b, d, j]
        joint_feature = joint_features[b * dof * joint_dim + d * joint_dim + j];
        // backward
        rgrad_j = rgrad * joint_feature;
        lgrad_j = lgrad * joint_feature;
      }
      else {
        rgrad_j = mat44();
        lgrad_j = mat44();
      }
      // reduce grad_kernel[d, o, i, j] (store in grad_kernel_buf[blockIdx, d, o, i, j])
      grad_kernel_value = reduce_register<blockSize>(rgrad_j, reduction_buffer);
      if (threadIdx.x == 0) {
        grad_kernel_buf[
          blockIdx.x * dof * output_dim * input_dim * 2 * joint_dim + \
          d * output_dim * input_dim * 2 * joint_dim + \
          o * input_dim * 2 * joint_dim + \
          i * 2 * joint_dim + \
          j] = grad_kernel_value;
      }
      // reduce grad_kernel[d, o, i, joint_dim + j] (store in grad_kernel_buf[blockIdx, d, o, i, joint_dim + j])
      grad_kernel_value = reduce_register<blockSize>(lgrad_j, reduction_buffer);
      if (threadIdx.x == 0) {
        grad_kernel_buf[
          blockIdx.x * dof * output_dim * input_dim * 2 * joint_dim + \
          d * output_dim * input_dim * 2 * joint_dim + \
          o * input_dim * 2 * joint_dim + \
          i * 2 * joint_dim + \
          joint_dim + j] = grad_kernel_value;
      }
    }
  }
}

void rodrigues_transform_multi_backward_cuda_impl(
  at::Tensor link_features,
  at::Tensor joint_features,
  at::Tensor kernel,
  at::Tensor output_features,
  at::Tensor grad_link_features,
  at::Tensor grad_joint_features,
  at::Tensor grad_kernel,
  at::Tensor grad_output_features
) {

  // get dimensions
  const int batch_size = link_features.size(0);
  const int dof = link_features.size(1);
  const int output_dim = kernel.size(1);
  const int input_dim = link_features.size(2);
  const int joint_dim = joint_features.size(2);

  // compute grid and block sizes
  const int num_threads_x = 128;
  int num_blocks_x = (batch_size + num_threads_x - 1) / num_threads_x;
  dim3 num_threads(num_threads_x, 1, 1);
  dim3 num_blocks(num_blocks_x, input_dim, dof);

  // set device
  const at::cuda::OptionalCUDAGuard device_guard(at::device_of(link_features));

  // allocate buffer for grad_joint_features
  at::Tensor grad_joint_features_buf = \
    at::zeros({input_dim, dof, joint_dim, batch_size}, link_features.options());
  
  // allocate buffer for grad_kernel
  at::Tensor grad_kernel_buf = \
    at::zeros({num_blocks_x, dof, output_dim, input_dim, 2 * joint_dim, 4, 4}, kernel.options());

  // get pointers
  mat44* link_features_ptr = reinterpret_cast<mat44*>(link_features.data_ptr());
  float* joint_features_ptr = joint_features.data_ptr<float>();
  mat44* kernel_ptr = reinterpret_cast<mat44*>(kernel.data_ptr());
  mat44* output_features_ptr = reinterpret_cast<mat44*>(output_features.data_ptr());
  mat44* grad_link_features_ptr = reinterpret_cast<mat44*>(grad_link_features.data_ptr());
  float* grad_joint_features_buf_ptr = grad_joint_features_buf.data_ptr<float>();
  mat44* grad_kernel_buf_ptr = reinterpret_cast<mat44*>(grad_kernel_buf.data_ptr());
  mat44* grad_output_features_ptr = reinterpret_cast<mat44*>(grad_output_features.data_ptr());

  // launch kernel for grad_link_features and grad_joint_features_buf
  rodrigues_transform_multi_backward_cuda_kernel<<<num_blocks, num_threads>>>(
    link_features_ptr,
    joint_features_ptr,
    kernel_ptr,
    batch_size,
    dof,
    output_dim,
    input_dim,
    joint_dim,
    output_features_ptr,
    grad_link_features_ptr,
    grad_joint_features_buf_ptr,
    grad_kernel_buf_ptr,
    grad_output_features_ptr
  );
  CUDA_CHECK(cudaGetLastError());

  // reduce grad_joint_features_buf
  grad_joint_features_buf = grad_joint_features_buf.sum(0);
  // permute: [dof, joint_dim, batch_size] -> [batch_size, dof, joint_dim]
  grad_joint_features_buf = grad_joint_features_buf.permute({2, 0, 1});
  // copy to grad_joint_features
  grad_joint_features.copy_(grad_joint_features_buf);

  // launch kernel for grad_kernel
  num_threads = dim3(num_threads_x, 1, 1);
  num_blocks = dim3(num_blocks_x, dof * output_dim * input_dim, 1);
  rodrigues_transform_multi_backward_kernel_kernel<num_threads_x><<<num_blocks, num_threads>>>(
    link_features_ptr,
    joint_features_ptr,
    kernel_ptr,
    batch_size,
    dof,
    output_dim,
    input_dim,
    joint_dim,
    output_features_ptr,
    grad_link_features_ptr,
    grad_joint_features_buf_ptr,
    grad_kernel_buf_ptr,
    grad_output_features_ptr
  );
  CUDA_CHECK(cudaGetLastError());

  // reduce grad_kernel_buf
  grad_kernel_buf = grad_kernel_buf.sum(0);
  // copy to grad_kernel
  grad_kernel.copy_(grad_kernel_buf);

}

} // namespace rodrigues_transform
