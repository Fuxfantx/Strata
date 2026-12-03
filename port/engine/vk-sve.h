// vk-sve.h - the `.sve` picture-embeddings record, one definition for its writer (strata-vision) and its reader (the
// engine).  Both are this repository's, so the file is an internal contract; the front end only concatenates the files
// and never parses one (port/docs/features/VISION.md).
//
//     u32 magic, u32 n_tokens, u32 n_embd, u32 flags
//     [ u32 version, u32 nx, u32 ny, u32 pos_type ]     only when flags bit 1 is set
//     f32 embd[n_tokens * n_embd]
//
// flags bit 0: the rows are row-major [n_tokens][n_embd].
// flags bit 1: the decoder grid follows (version 2).  pos_type is kPosMrope for an M-RoPE text model, whose rows take
//              [t,y,x,z] from nx, ny and the row index, or kPosScalar for a text-only model, whose rows take one
//              position each.  Without the bit the record is the four-word record the first version wrote, so a
//              text-only picture written by this build still reads there.
#pragma once

#include <cstdint>

namespace strata {
namespace sve {

inline constexpr uint32_t kMagic        = 0x314D5653u;   // 'S','V','M','1' little endian
inline constexpr uint32_t kFlagRowMajor = 1u << 0;
inline constexpr uint32_t kFlagGrid     = 1u << 1;
inline constexpr uint32_t kVersion      = 2;
inline constexpr uint32_t kPosScalar    = 0;   // one position per row
inline constexpr uint32_t kPosMrope     = 1;   // [t,y,x,z] per row

}  // namespace sve
}  // namespace strata
