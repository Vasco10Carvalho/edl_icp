#####################################
## tensorrt specific configuration ##
#####################################

set(_CUDA_INCLUDE_HINTS
  /usr/local/cuda/include
  /usr/local/cuda/targets/x86_64-linux/include
  /usr/local/cuda-12.1/targets/x86_64-linux/include
  /usr/local/cuda-11.8/targets/x86_64-linux/include
)

set(_CUDA_LIBRARY_HINTS
  /usr/local/cuda/lib64
  /usr/local/cuda/targets/x86_64-linux/lib
  /usr/local/cuda-12.1/targets/x86_64-linux/lib
  /usr/local/cuda-11.8/targets/x86_64-linux/lib
  /usr/lib/x86_64-linux-gnu
)

set(_TENSORRT_INCLUDE_HINTS
  /usr/include/x86_64-linux-gnu
  /usr/include
)

set(_TENSORRT_LIBRARY_HINTS
  /usr/lib/x86_64-linux-gnu
  /usr/lib
)

find_path(CUDA_RUNTIME_INCLUDE_DIR
  NAMES cuda_runtime.h
  HINTS ${_CUDA_INCLUDE_HINTS}
)

find_library(CUDART_LIBRARY
  NAMES cudart
  HINTS ${_CUDA_LIBRARY_HINTS}
)

find_path(TENSORRT_INCLUDE_DIR
  NAMES NvInfer.h
  HINTS ${_TENSORRT_INCLUDE_HINTS}
)

find_library(NVINFER
  NAMES nvinfer
  HINTS ${_TENSORRT_LIBRARY_HINTS}
)

find_library(NVINFERPLUGIN
  NAMES nvinfer_plugin
  HINTS ${_TENSORRT_LIBRARY_HINTS}
)

find_library(NVPARSERS
  NAMES nvparsers
  HINTS ${_TENSORRT_LIBRARY_HINTS}
)

find_library(NVONNXPARSER
  NAMES nvonnxparser
  HINTS ${_TENSORRT_LIBRARY_HINTS}
)

find_library(NVONNXPARSERRUNTIME
  NAMES nvonnxparser_runtime
  HINTS ${_TENSORRT_LIBRARY_HINTS}
)

if(CUDA_RUNTIME_INCLUDE_DIR AND CUDART_LIBRARY AND TENSORRT_INCLUDE_DIR AND
   NVINFER AND NVINFERPLUGIN AND NVPARSERS AND NVONNXPARSER)
  message("TensorRT available!")
  message("CUDA runtime include: ${CUDA_RUNTIME_INCLUDE_DIR}")
  message("CUDA runtime lib: ${CUDART_LIBRARY}")
  message("TensorRT include: ${TENSORRT_INCLUDE_DIR}")
  message("NVINFER: ${NVINFER}")
  message("NVINFERPLUGIN: ${NVINFERPLUGIN}")
  message("NVPARSERS: ${NVPARSERS}")
  message("NVONNXPARSER: ${NVONNXPARSER}")
  if(NVONNXPARSERRUNTIME)
    message("NVONNXPARSERRUNTIME: ${NVONNXPARSERRUNTIME}")
  else()
    message("NVONNXPARSERRUNTIME: optional library not found, continuing without it")
  endif()

  set(TENSORRT_LIBRARIES
    ${CUDART_LIBRARY}
    ${NVINFER}
    ${NVINFERPLUGIN}
    ${NVPARSERS}
    ${NVONNXPARSER}
  )

  if(NVONNXPARSERRUNTIME)
    list(APPEND TENSORRT_LIBRARIES ${NVONNXPARSERRUNTIME})
  endif()

  set(TENSORRT_INCLUDE_DIRS
    ${CUDA_RUNTIME_INCLUDE_DIR}
    ${TENSORRT_INCLUDE_DIR}
  )

  message("All togheter now (libs): ${TENSORRT_LIBRARIES}")
  message("All togheter now (inc): ${TENSORRT_INCLUDE_DIRS}")
  set(TENSORRT_FOUND ON)
else()
  message("TensorRT NOT Available")
  message("CUDA_RUNTIME_INCLUDE_DIR: ${CUDA_RUNTIME_INCLUDE_DIR}")
  message("CUDART_LIBRARY: ${CUDART_LIBRARY}")
  message("TENSORRT_INCLUDE_DIR: ${TENSORRT_INCLUDE_DIR}")
  message("NVINFER: ${NVINFER}")
  message("NVINFERPLUGIN: ${NVINFERPLUGIN}")
  message("NVPARSERS: ${NVPARSERS}")
  message("NVONNXPARSER: ${NVONNXPARSER}")
  message("NVONNXPARSERRUNTIME: ${NVONNXPARSERRUNTIME}")
  set(TENSORRT_FOUND OFF)
endif()
