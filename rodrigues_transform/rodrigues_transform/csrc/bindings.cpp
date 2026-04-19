#include <torch/extension.h>
#include "rodrigues_transform.h"

namespace rodrigues_transform {

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("rodrigues_transform_multi_forward_cuda", &rodrigues_transform_multi_forward_cuda);
  m.def("rodrigues_transform_multi_backward_cuda", &rodrigues_transform_multi_backward_cuda);
}

}  // namespace rodrigues_transform
