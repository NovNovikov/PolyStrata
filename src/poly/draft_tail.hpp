// Feed the draft state and the language-model head from the same target residual.
// Most architectures share the normalized rows. MiMo's NextN instead takes the raw
// residual, and its own learned hnorm is applied later, independently of the LM head.
#pragma once

namespace strata::poly {

template <class Copy, class Normalize>
float* target_draft_tail(int first, int rows, bool want_head, bool raw_draft,
                         float* draft, float* head, Copy&& copy, Normalize&& normalize) {
    if (draft && raw_draft) {
        copy(first, rows, draft);
        if (!want_head) return nullptr;
        normalize(first, rows, head);
        return head;
    }
    float* out = draft ? draft : head;
    normalize(first, rows, out);
    return out;
}

}  // namespace strata::poly
