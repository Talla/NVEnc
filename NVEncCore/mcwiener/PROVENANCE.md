# MCWiener implementation notes

- `mcw_native.cu` holds the engine: a ring of 17 source frames, image pyramids, motion estimation, the merge and cleanup of the main and coarse layers, and the recombination of both. The kernels are in the `.cuh` files and in `cuda_kernels.cu` and `mcw_field_kernels.cu`, which it includes.
- Images are accumulated in FP32. The fits of `box` use FP64 where the FP32 range is not safe; this is counted and logged.
- `strength=1` uses `mcw_main_merge`. Other values use `mcw_main_merge_scaled`, which calculates only the merge ratio in FP64.
- `texture=on` is implemented in `mcw_texture_kernels.cuh` and `mcw_texture_impl.cuh`. The merge and cleanup kernels are templates; `texture=off` uses the variants without texture detection. The noise factor is estimated on the device from the current and earlier frames only.
- The filter does not call `cudaSetDevice`: NVEnc owns the active CUDA context and passes the stream.
- The kernels are compiled without fast math. They also compile for compute capability 7.5, but the engine requires 8.6 or newer.
- cuFFT is linked dynamically. On Windows its DLL has to be next to the executable.
- `measure/` holds the noise measurement and the profile writer.
