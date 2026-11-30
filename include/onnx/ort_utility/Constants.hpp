#pragma once

#include <string>
#include <vector>

namespace ort_utility {

// ONNX Runtime constants
// constexpr const char* ORT_API_VERSION = "1.16.0";
constexpr const char* ORT_RUNTIME_VERSION = "1.16.0";

// Common tensor dimensions
constexpr int DEFAULT_BATCH_SIZE = 1;
constexpr int DEFAULT_CHANNELS = 3;
constexpr int DEFAULT_HEIGHT = 224;
constexpr int DEFAULT_WIDTH = 224;

// Memory management constants
constexpr size_t DEFAULT_MEMORY_LIMIT = 1024 * 1024 * 1024; // 1GB

// Session options
constexpr int DEFAULT_INTER_OP_THREADS = 1;
constexpr int DEFAULT_INTRA_OP_THREADS = 1;

} // namespace ort_utility
