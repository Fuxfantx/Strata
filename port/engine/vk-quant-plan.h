// vk-quant-plan.h - the opt-in per-tensor precision/layout plan and the expert-order hook.
//
// `--quant-plan FILE` (or STRATA_VK_QUANT_PLAN) names a JSON document that the engine resolves against the model
// header *before* llama.cpp allocates a single weight buffer, so a plan changes the load itself and not a kernel at
// run time:
//
//   * a tensor-name regex -> effective type (`f16`, `q8_0`, `f32`, or the pack's own) is materialised as a companion
//     GGUF built from the pack's own bytes (the loader's existing multi-file path), so the promoted tensor is a real
//     weight buffer of the target type, not a graph-time cast;
//   * a per-type codebook (`pack` / `affine` / `int8`+layout) is published to the loader through the variables the
//     Hy4c codebook already reads (STRATA_HY4C_AFFINE, STRATA_VK_HY4C_LAYOUT);
//   * a per-layer expert permutation / tier re-map is written to a resolved sidecar that hy4flash.cpp applies to its
//     tier tables (no weight copy; the router's ids follow the same map).
//
// The plan is default-off.  With no plan every path behaves as before, including the production q4_0 cache and the
// text stream.  An invalid plan fails the load with the line and rule that were wrong: a silently ignored plan would
// look like a measurement.
//
// The accepted field set is documented in port/docs/features/QUANT-PLAN.md and mirrors the P0 table in
// Hy4-Works/RUNTIME-TUNING-PLAN.md 5.12.
#pragma once

#include "ggml.h"

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace strata {

// One `rules` entry: a regex over GGUF tensor names and the effective type/format the plan asks for.
struct QuantRule {
    std::string pattern;      // ECMAScript regex; a rule matches when regex_search finds it anywhere in the name
    std::string type = "keep";// keep | f16 | q8_0 | f32 | the source type's own name (csq4, csq8, vq4_128, vq4_64)
    std::string codebook;     // "" (inherit) | pack | affine | int8
    std::string layout;       // "" (inherit) | v1 | int8
    std::string scale;        // "" (inherit) | block (the only form this pack format carries)
    std::string note;
    bool        has_affine = false;
    double      affine_a = 0.0;   // the affine line: level(k) = a + s*k
    double      affine_s = 0.0;
};

// One `experts` entry: a per-layer remap, applied to the tier tables at load without touching a weight.
//
//   permute  perm[g] = the pack expert whose weights serve logical expert g.  The graph gathers the router logits
//            and biases by the same permutation, so with the same router kernels the result is bit-identical to the
//            unpermuted model; it is the reversible id-mapping test.
//   retier   hot/warm/cold list the global ids in physical slot order: ids[t][j] is the expert served by local row j
//            of tier t.  The router is not permuted, so on a pack whose rows were not written in this order the
//            experiment measures a routing change; on a repacked pack it is the frequency-ordering A/B.
struct ExpertOrderRule {
    int layer = -1;                 // 0..block_count-1; -1 means "*" (every block, expanded by the engine)
    std::string mode;               // permute | retier
    std::vector<int32_t> perm;      // permute: exactly n_expert global ids, a bijection
    std::array<std::vector<int32_t>, 3> tiers;  // retier: hot, warm, cold, in physical slot order
};

struct QuantPlan {
    int version = 1;
    std::string description;
    std::string codebook;          // top-level default for rules that do not set one
    std::string layout;
    std::string scale;
    // The affine line, per CSQ type: level(k) = a + s*k.  A plan-level [a, s] fills both keys; a per-type object
    // fills the one it names.  The kernel holds one line per type, so the pair is a per-type decision.
    std::map<std::string, std::array<double, 2>> affine;
    std::vector<QuantRule> rules;
    std::vector<ExpertOrderRule> experts;
    std::string source;            // the path it was read from
    std::string text;              // the exact bytes, for the companion hash and the run record
};

// Read and parse one plan.  Returns false and fills `err` with the first problem (line/offset included).
bool load_quant_plan(const std::string & path, QuantPlan & out, std::string & err);

// One tensor whose effective type differs from the pack's.
struct QuantTensorMatch {
    std::string name;
    ggml_type   from = GGML_TYPE_F32;
    ggml_type   to   = GGML_TYPE_F32;
    size_t      bytes_from = 0;
    size_t      bytes_to   = 0;
    int         rule = -1;         // index into plan.rules, -1 for a top-level rule
};

// What the plan resolves to on one pack.  `resolve_quant_plan` opens the model header, applies the rules in file
// order (the first matching rule wins), and checks the group-level constraints the kernels impose.
struct QuantPlanResolution {
    std::vector<QuantTensorMatch> promotes;
    // One codebook decision per source type the plan touches: csq4 / csq8.  The kernel holds one codebook per type
    // per process, so two conflicting decisions on the same type are an error, not a per-tensor override.
    std::vector<std::pair<std::string, std::string>> codebook;    // type -> pack|affine|int8
    std::vector<std::pair<std::string, std::array<double, 2>>> affine;  // csq4/csq8 -> (a, s)
    std::string layout;            // "" (pack), "v1", "int8"
    int  matched = 0;              // tensors any rule selected
    int  promoted = 0;             // tensors whose effective type changes
    int  skipped = 0;              // selected but not eligible (scale companions, norms, ...)
    size_t bytes_before = 0;
    size_t bytes_after = 0;
    std::vector<int> rule_hits;
    std::vector<std::string> warnings;
    int  expert_rules = 0;
    int  expert_layers = 0;
    int  n_expert = 0;
    int  n_block = 0;              // blocks the header declares, including an in-pack nextn block
    bool expert_permute = false;   // at least one permute rule: the router must be gathered
    bool expert_retier = false;
};

// Resolve the plan against the model header.  Returns false and fills `err` for a plan the load cannot honour.
bool resolve_quant_plan(const QuantPlan & plan, const std::string & model_path,
                        QuantPlanResolution & out, std::string & err);

// The one log block every plan prints at load: matched/promoted tensors, the byte delta, the group decisions, and
// the warning lines.  The H3 ledger reports the committed bytes afterwards; this line is the plan's own estimate.
void log_quant_plan(const QuantPlan & plan, const QuantPlanResolution & res);

// A stable short hash of the plan text and the pack size: the derived companion and sidecar names carry it, so a
// plan edited between runs cannot be served from an older companion.
std::string quant_plan_hash(const std::string & plan_text, size_t pack_bytes);

// The resolved sidecar hy4flash.cpp reads (STRATA_VK_EXPERT_PLAN).  One line per ordinary decision (comments) and
// one `expert` line per layer, or `expert *` for the rule's own wildcard (the loader expands it where the pack's tier
// widths match):
//   expert <layer> permute <n_expert> <id...>
//   expert <layer> retier <n_hot> <id...> <n_warm> <id...> <n_cold> <id...>
// A file with no `expert` line leaves the expert tables exactly as the pack wrote them.
bool write_quant_plan_sidecar(const std::string & path, const QuantPlan & plan, const QuantPlanResolution & res,
                              std::string & err);

} // namespace strata
