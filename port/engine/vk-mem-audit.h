// vk-mem-audit.h - the one-shot resident-memory ledger (STRATA_VK_MEM_AUDIT=1, or --mem-audit).
#pragma once

#include "llama.h"

namespace strata {

struct Options;

bool mem_audit_enabled();

// `phase` is "load" or "first-token".  `kv_actual` is the cache type the context really got; a quantised request
// that the engine refused stays on f16, and the ledger says so instead of implying the allocation succeeded.
// `draft_ctx` is the MTP draft context when one runs: its KV, its context allocation and its scheduler buffers are a
// separate row, because none of them are in the target's memory breakdown.
void mem_audit_snapshot(const char * phase, llama_context * ctx, const llama_model * model, const Options & opt,
                        const char * kv_actual, llama_context * draft_ctx = nullptr);

} // namespace strata
