// Optional post-LM device hook (null by default): lets a consumer compiled into the same artifact read the final
// post-LM candidates (read-only; e.g. CRAG's GRiD self-collision shadow). Types shared with hjcd_tree_lm.cu.
#pragma once
#include <atomic>
namespace hjcd_tree {
using PostLmHookF32 = void (*)(const float* d_x, const float* d_base, int B, int N);
using PostLmHookF64 = void (*)(const double* d_x, const double* d_base, int B, int N);
// H5: atomic, so enabling / disabling the shadow concurrently with a solve is not a data race (read once per solve)
extern std::atomic<PostLmHookF32> g_post_lm_hook_f32;
extern std::atomic<PostLmHookF64> g_post_lm_hook_f64;
}  // namespace hjcd_tree
