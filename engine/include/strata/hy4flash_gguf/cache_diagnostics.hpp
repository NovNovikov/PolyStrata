#pragma once
// Numeric request metadata only. Never put token IDs, paths, hashes, prompt
// text, image bytes, user IDs or exception strings in this record.
#include <algorithm>
#include <array>
#include <cstdint>
#include <locale>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace strata::hy4_flash {
struct CacheDiagnostics {
    uint64_t request=0;
    int prompt=0,group=1,reused=0,computed=-1;
    double restore_ms=0,compute_ms=-1,first_output_ms=-1;
    bool prefill_complete=false;
    const char* reuse_policy="not_attempted";
    const char* source="none";
    const char* live_status="not_measured",*ram_status="not_measured",*disk_status="not_measured";
    const char* disk_plan="not_measured",*disk_store="not_measured",*disk_failure="none";
    const char* park_status="not_measured",*restore_error="none";
    // An image-aware reader can fill these scalars; never store the digest.
    int image_common=-1,live_image_limit=-1,ram_image_common=-1,ram_donor_image_common=-1;
    const char* image_status="not_measured",*ram_image_status="not_measured",*projection_status="not_applicable";
    int image_count=-1,image_rows=-1,projection_encoded=-1,projection_ram_hits=-1,projection_disk_hits=-1,
        projection_retained_spill=-1,projection_duplicates=-1;
    double vision_prepare_ms=-1,vision_plan_ms=-1,vision_commit_ms=-1;
    const char* vision_commit_status="not_attempted";
    uint64_t vision_capture_bytes_peak=0;
    int projection_files=-1,projection_planned_depth=-1,projection_persisted_depth=-1,projection_approved_marks=-1;
    uint64_t projection_bytes=0,projection_evictions=0,projection_evicted_now=0,projection_eviction_start=0;
    int live_tokens=-1,live_available=-1,live_lcp=-1,live_aligned=-1,live_swa_first=-1,live_swa_last=-1,live_swa_intervals=-1,live_best=-1;
    int ram_files=-1,ram_lcp=-1,ram_best=-1,ram_donor_lcp=-1,ram_swa_first=-1,ram_swa_last=-1,ram_swa_intervals=-1,park_depth=0;
    uint64_t ram_bytes=0,ram_evictions=0,ram_evicted_now=0;
    int disk_files=-1,disk_eligible=-1,disk_key_matches=-1,disk_deepest=-1,disk_key_depth=-1,
        disk_exact_depth=-1,disk_identity_unavailable=-1,disk_restored=0,disk_attempted=0,disk_rejected=0;
    int disk_last_failed_depth=0,disk_requested_depth=0;
    uint64_t disk_bytes=0,disk_quota_bytes=0,disk_quota_files=0,disk_evictions=0,disk_evicted_now=0;
    size_t requested_marks=0;
    bool disk_snapshot_seen=false;
    uint64_t disk_eviction_start=0;
    bool keep_turn=true;
    struct Mark { int depth=0; const char* status="not_reached"; };
    std::array<Mark,5> marks{};
    size_t mark_count=0;
    void set_marks(const std::vector<int>& depths) {
        mark_count=std::min(depths.size(),marks.size());
        for(size_t i=0;i<mark_count;++i)marks[i]={depths[i],"not_reached"};
    }
    void mark(int depth,const char* why) {
        for(size_t i=0;i<mark_count;++i)if(marks[i].depth==depth) { if(!(std::string_view(marks[i].status)=="saved" && std::string_view(why)=="existing") &&
               !(std::string_view(marks[i].status)=="vision_sidecar_unavailable" && std::string_view(why)=="vision_mark_unavailable"))marks[i].status=why;return; }
    }
    void close_pending(const char* reason) {
        for(size_t i=0;i<mark_count;++i)if(std::string_view(marks[i].status)=="captured_pending")marks[i].status=reason;
    }
    // Called at the end of the actual prefill phase (including any checkpoint
    // writes), not at the first sample. DFly can lazily load a draft after it.
    // A cancellation before the tail records elapsed partial work instead.
    void finish_prefill(double elapsed,bool complete) {
        if(prefill_complete)return;
        compute_ms=elapsed;prefill_complete=complete;
    }
    std::string mark_text(bool with_status) const {
        std::ostringstream o;o.imbue(std::locale::classic());
        if(!mark_count)return "none";
        for(size_t i=0;i<mark_count;++i) {
            if(i)o<<',';
            o<<marks[i].depth;
            if(with_status)o<<':'<<marks[i].status;
        }
        return o.str();
    }
    std::string restore_line() const {
        std::ostringstream o;o.imbue(std::locale::classic());o.setf(std::ios::fixed);o.precision(3);
        o<<"request="<<request<<" prompt="<<prompt<<" group="<<group<<" policy="<<reuse_policy
         <<" source="<<source<<" restore_error="<<restore_error<<" reused="<<reused<<" recalc_planned="<<std::max(0,prompt-reused)<<" restore_ms="<<restore_ms
         <<" live="<<live_status<<" live_tokens="<<live_tokens<<" live_available="<<live_available
         <<" live_lcp="<<live_lcp<<" live_aligned="<<live_aligned<<" live_swa_first="<<live_swa_first
         <<" live_swa_last="<<live_swa_last<<" live_swa_intervals="<<live_swa_intervals<<" live_best="<<live_best
         <<" ram="<<ram_status<<" ram_files="<<ram_files<<" ram_lcp="<<ram_lcp<<" ram_best="<<ram_best
         <<" ram_image_common="<<ram_image_common<<" ram_donor_image_common="<<ram_donor_image_common<<" ram_image="<<ram_image_status
         <<" ram_donor_lcp="<<ram_donor_lcp<<" ram_swa_first="<<ram_swa_first<<" ram_swa_last="<<ram_swa_last<<" ram_swa_intervals="<<ram_swa_intervals
         <<" ram_park="<<park_status<<" ram_park_depth="<<park_depth<<" ram_bytes="<<ram_bytes
         <<" ram_evictions="<<ram_evictions<<" ram_evicted_now="<<ram_evicted_now
         <<" disk="<<disk_status<<" disk_plan="<<disk_plan<<" disk_store="<<disk_store
         <<" disk_files="<<disk_files<<" disk_eligible="<<disk_eligible<<" disk_key_matches="<<disk_key_matches
         <<" disk_identity_unavailable="<<disk_identity_unavailable<<" disk_deepest="<<disk_deepest<<" disk_key_depth="<<disk_key_depth<<" disk_exact_depth="<<disk_exact_depth
         <<" disk_requested_depth="<<disk_requested_depth<<" disk_restored="<<disk_restored
         <<" disk_attempted="<<disk_attempted<<" disk_rejected="<<disk_rejected
         <<" disk_last_failed_depth="<<disk_last_failed_depth<<" disk_failure="<<disk_failure
         <<" disk_bytes="<<disk_bytes<<" disk_quota_bytes="<<disk_quota_bytes<<" disk_quota_files="<<disk_quota_files
         <<" disk_evictions="<<disk_evictions<<" requested_marks="<<requested_marks<<" marks="<<mark_text(false)
         <<" keep_turn="<<(keep_turn?1:0)<<" image="<<image_status<<" image_common="<<image_common
         <<" live_image_limit="<<live_image_limit<<" vision_prepare_ms="<<vision_prepare_ms
         <<" projection="<<projection_status<<" image_count="<<image_count<<" image_rows="<<image_rows
         <<" projection_encoded="<<projection_encoded<<" projection_ram_hits="<<projection_ram_hits
         <<" projection_disk_hits="<<projection_disk_hits<<" projection_retained_spill="<<projection_retained_spill
         <<" projection_duplicates="<<projection_duplicates<<" vision_plan_ms="<<vision_plan_ms
         <<" projection_planned_depth="<<projection_planned_depth<<" projection_approved_marks="<<projection_approved_marks
         <<" projection_files="<<projection_files<<" projection_bytes="<<projection_bytes<<" projection_evictions="<<projection_evictions;
        return o.str();
    }
    std::string save_line() const {
        std::ostringstream o;o.imbue(std::locale::classic());o.setf(std::ios::fixed);o.precision(3);
        o<<"request="<<request<<" recalc_done="<<computed<<" prefill_ms="<<compute_ms
         <<" prefill_complete="<<(prefill_complete?1:0)<<" first_output_ms="<<first_output_ms
         <<" marks="<<mark_text(true)<<" disk_store="<<disk_store<<" disk_files="<<disk_files
         <<" disk_bytes="<<disk_bytes<<" disk_evictions="<<disk_evictions<<" disk_evicted_now="<<disk_evicted_now
         <<" projection_files="<<projection_files<<" projection_bytes="<<projection_bytes
         <<" projection_evictions="<<projection_evictions<<" projection_evicted_now="<<projection_evicted_now
         <<" projection_persisted_depth="<<projection_persisted_depth<<" vision_commit_ms="<<vision_commit_ms
         <<" vision_commit="<<vision_commit_status<<" vision_capture_bytes_peak="<<vision_capture_bytes_peak;
        return o.str();
    }
};
}
