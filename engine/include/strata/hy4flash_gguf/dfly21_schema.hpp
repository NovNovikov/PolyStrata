// Shared GGUF v3 contract for Hy4.1-Flash DFly drafters (Schema v1 / DFly2.0 and Schema v2 / DFly2.1).
// Matches tools/hy4_flash/convert_dfly21.py and Hy4.1-flash-DFly2.1-Q8_0.gguf verbatim.
#pragma once

#include "strata/artifact/gguf_reader.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace strata::hy4_flash::dfly_schema {

inline constexpr const char* kArch = "hy_v4_next_dfly";
inline constexpr const char* kPrefix = "hy_v4_next_dfly.";

// Schema versions
inline constexpr uint32_t kSchemaV1_Dfly20 = 1;  // block_size=6 (kMaxK=5), slot0, hidden_correction, 92 tensors
inline constexpr uint32_t kSchemaV2_Dfly21 = 2;  // block_size=8 (kMaxK=7), fuse012, rank-128 logit_correction, 96 tensors

// DFly2.1 canonical Hy4.1-Flash defaults
inline constexpr int kDfly21BlockSize = 8;
inline constexpr int kDfly21MaxDrafts = 7;
inline constexpr int kDfly21MaskTokenId = 120009;
inline constexpr int kDfly21LogitCorrectionRank = 128;
inline constexpr int kDfly21LogitCorrectionInter = 3072;
inline constexpr int kDfly21LogitCorrectionSlots = 7;
inline constexpr int kDfly21Layers = 5;
inline constexpr int kDfly21TotalTensors = 96;

// Metadata keys under `hy_v4_next_dfly.*`
inline constexpr const char* kKnownArchKeys[] = {
    "schema_version",
    "dfly_version",
    "block_size",
    "max_draft_tokens",
    "attention.causal",
    "block_count",
    "context_length",
    "embedding_length",
    "feed_forward_length",
    "attention.head_count",
    "attention.head_count_kv",
    "attention.q_lora_rank",
    "attention.kv_lora_rank",
    "attention.key_length",
    "attention.value_length",
    "attention.key_length_mla",
    "attention.value_length_mla",
    "rope.dimension_count",
    "rope.freq_base",
    "attention.layer_norm_rms_epsilon",
    "target_kv_layers",
    "target_index_layers",
    "target_index_top_k",
    "mtp_fusion",
    "hidden_correction_length",
    "has_hidden_correction",
    "has_logit_correction",
    "logit_correction_length",
    "logit_correction_rank",
    "logit_correction_num_slots",
    "has_confidence_head",
    "confidence_head_with_lc",
    "sample_from_anchor",
    "rope_layout",
    "source_mrope_sections",
};

// The DFly2.1 converter shipped with PolyStrata 0.2.41 used these
// five spellings. Only schema v2 accepts them, and all are interpreted or
// checked below; they are not an exemption from architecture validation.
inline constexpr const char* kLegacyV2ArchKeys[] = {
    "attn_post_proj_norm", "enable_logit_correction", "logit_correction_intermediate_size",
    "enable_hidden_correction", "use_mtp_fuse012",
};

inline bool known_arch_key(const std::string& field, bool is_v2) {
    for (const char* k : kKnownArchKeys) if (field == k) return true;
    if (is_v2) for (const char* k : kLegacyV2ArchKeys) if (field == k) return true;
    return false;
}

struct V2Correction {
    uint64_t length = 0, rank = 0, slots = 0;
    bool enabled = false, confidence_with_lc = false;
};

// Normalize both schema-v2 converters' metadata before validating tensor
// shapes. Do not silently use one value if both aliases disagree.
inline V2Correction read_v2_correction(const strata::GgufFile& f, uint64_t embedding,
                                       uint64_t block_size, std::vector<std::string>& bad) {
    using strata::MetaType;
    const auto read = [&](const char* field, MetaType type) -> std::optional<uint64_t> {
        const std::string name = std::string(kPrefix) + field;
        const auto* v = f.get(name);
        if (!v) return std::nullopt;
        if (v->type != type) {
            bad.push_back("key " + name + " has the wrong type");
            return std::nullopt;
        }
        return v->u;
    };
    const auto alias = [&](const char* canonical, const char* legacy, MetaType type) {
        const auto a = read(canonical, type), b = read(legacy, type);
        if (a && b && *a != *b)
            bad.push_back(std::string("conflicting ") + kPrefix + canonical + " and " + kPrefix + legacy);
        return a ? a : b;
    };
    const auto expect = [&](const char* field, std::optional<uint64_t> v, bool expected) {
        if (v && (*v != 0) != expected)
            bad.push_back(std::string(kPrefix) + field + " must be " + (expected ? "true" : "false") +
                          " for DFly2.1");
    };

    V2Correction out;
    const auto width = alias("logit_correction_length", "logit_correction_intermediate_size", MetaType::U32);
    // The old converter emitted hidden_correction_length as a duplicate
    // of its logit MLP width, despite disabling the hidden-correction path.
    const auto hidden_width = read("hidden_correction_length", MetaType::U32);
    if (f.get(std::string(kPrefix) + "logit_correction_intermediate_size") && width && hidden_width &&
        *width != *hidden_width)
        bad.push_back(std::string("conflicting ") + kPrefix + "logit_correction_intermediate_size and " +
                      kPrefix + "hidden_correction_length");
    out.length = width.value_or(hidden_width.value_or(embedding));
    if (out.length == 0) bad.push_back("logit_correction_length must be > 0");
    const auto rank = read("logit_correction_rank", MetaType::U32);
    if (!rank && !f.get(std::string(kPrefix) + "logit_correction_rank"))
        bad.push_back(std::string("missing key ") + kPrefix + "logit_correction_rank");
    out.rank = rank.value_or(0);
    out.slots = read("logit_correction_num_slots", MetaType::U32).value_or(block_size >= 2 ? block_size - 1 : 0);
    out.enabled = alias("has_logit_correction", "enable_logit_correction", MetaType::BOOL).value_or(out.rank > 0) != 0;
    out.confidence_with_lc = read("confidence_head_with_lc", MetaType::BOOL).value_or(out.enabled) != 0;
    expect("has_hidden_correction", read("has_hidden_correction", MetaType::BOOL), false);
    expect("enable_hidden_correction", read("enable_hidden_correction", MetaType::BOOL), false);
    expect("attn_post_proj_norm", read("attn_post_proj_norm", MetaType::BOOL), true);
    expect("use_mtp_fuse012", read("use_mtp_fuse012", MetaType::BOOL), true);
    return out;
}

// DFly2.1 Schema v2 global tensor names (16 tensors; layers blk.0..4 have 16 tensors each -> 96 total)
inline constexpr const char* kV2OutputNorm = "output_norm.weight";
inline constexpr const char* kV2FusionEnorm = "dfly_fusion_enorm.weight";
inline constexpr const char* kV2FusionHnorm = "dfly_fusion_hnorm.weight";
inline constexpr const char* kV2FusionEh = "dfly_fusion_eh.weight";
inline constexpr const char* kV2FusionGate = "dfly_fusion_gate.weight";
inline constexpr const char* kV2FusionGate1 = "dfly_fusion_gate1.weight";
inline constexpr const char* kV2FusionGate2 = "dfly_fusion_gate2.weight";
inline constexpr const char* kV2LcHnorm = "dfly_logit_correction_hnorm.weight";
inline constexpr const char* kV2LcEnorm = "dfly_logit_correction_enorm.weight";
inline constexpr const char* kV2LcGate = "dfly_logit_correction_gate.weight";
inline constexpr const char* kV2LcUp = "dfly_logit_correction_up.weight";
inline constexpr const char* kV2LcDown = "dfly_logit_correction_down.weight";
inline constexpr const char* kV2LcOut = "dfly_logit_correction_out.weight";
inline constexpr const char* kV2LcSlotScale = "dfly_logit_correction_slot_scale.weight";
inline constexpr const char* kV2ConfWeight = "dfly_confidence.weight";
inline constexpr const char* kV2ConfBias = "dfly_confidence.bias";

}  // namespace strata::hy4_flash::dfly_schema
