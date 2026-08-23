from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension


CUDA_DIR = "lib/models/deformers/fast_snarf/cuda"


setup(
    name="digs-avatar",
    version="0.1.0",
    description="DiGS-Avatar training and inference code",
    packages=[],
    ext_modules=[
        CUDAExtension(
            "fuse_cuda",
            [
                f"{CUDA_DIR}/fuse_kernel/fuse_cuda.cpp",
                f"{CUDA_DIR}/fuse_kernel/fuse_cuda_kernel.cu",
            ],
        ),
        CUDAExtension(
            "filter_cuda",
            [
                f"{CUDA_DIR}/filter/filter.cpp",
                f"{CUDA_DIR}/filter/filter_kernel.cu",
            ],
        ),
        CUDAExtension(
            "precompute_cuda",
            [
                f"{CUDA_DIR}/precompute/precompute.cpp",
                f"{CUDA_DIR}/precompute/precompute_kernel.cu",
            ],
        ),
    ],
    cmdclass={"build_ext": BuildExtension},
)
