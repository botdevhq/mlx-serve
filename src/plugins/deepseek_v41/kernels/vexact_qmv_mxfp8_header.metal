// Adapted from MLX `mlx/backend/metal/kernels/fp8.h` (Copyright © 2025-2026 Apple Inc.).
// Exact bit-for-bit fp8_e4m3 -> half -> float and fp8_e8m0 -> float conversions matching MLX's `fp_qmv_fast`.
inline float4 vexact_fp8_e4m3x4_to_float4(uint32_t word) {
  const ushort4 b = ushort4(
      ushort(word & 0xFFu),
      ushort((word >> 8) & 0xFFu),
      ushort((word >> 16) & 0xFFu),
      ushort((word >> 24) & 0xFFu));
  const ushort4 v = b & ushort4(127);
  const ushort4 sign_bit = (b & ushort4(128)) << ushort4(8);
  const ushort4 u = (v << ushort4(7)) | (((v + ushort4(1)) >> ushort4(7)) << ushort4(14)) | sign_bit;
  const half4 h = as_type<half4>(u) * half4(256.0h);
  return float4(h);
}

inline float vexact_fp8_e8m0_to_float(uint8_t bits) {
  uint32_t out = (bits == 0)
      ? 0x400000u
      : (bits == 0xFFu ? 0x7FC00000u : (static_cast<uint32_t>(bits) << 23));
  return as_type<float>(out);
}
