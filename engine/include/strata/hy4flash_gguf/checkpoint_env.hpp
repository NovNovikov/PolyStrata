#pragma once
#include <algorithm>
#include <string>
#include <vector>

namespace strata::hy4_flash {
// Only the Windows environment-name semantics changed. Do not invalidate an
// unaffected Linux checkpoint or a different model family's identity.
inline constexpr const char* hy4_checkpoint_env_schema(bool windows) {
    return windows?"hy4-windows-crt-env-v2":"";
}
inline bool hy4_checkpoint_env(char* const* variables,bool windows,std::vector<std::string>& out) {
    out.clear();
    for(auto v=variables;v && *v;++v) {
        std::string one=*v;
        const auto eq=one.find('=');
        if(windows) {
            // Drive pseudo-variables start with '='; values are never folded.
            for(std::size_t i=0;i<one.size() && i<eq;++i)
                if(one[i]>='a' && one[i]<='z')one[i]=char(one[i]-'a'+'A');
        }
        if(one.starts_with("STRATA_HY4_") || one.starts_with("HY4_FLASH_") || one.starts_with("STRATA_DF_")) {
            if(windows && eq==std::string::npos)return false;
            out.push_back(std::move(one));
        }
    }
    std::sort(out.begin(),out.end());
    if(windows) {
        // Matching duplicate definitions are equivalent. Conflicting
        // definitions are ambiguous across CRT / Win32; fail closed rather
        // than produce an identity that can restore the wrong route.
        for(std::size_t i=1;i<out.size();++i) {
            if(out[i]==out[i-1])continue;
            const auto eq=out[i].find('=');
            if(eq==out[i-1].find('=') && out[i].compare(0,eq,out[i-1],0,eq)==0)return false;
        }
        out.erase(std::unique(out.begin(),out.end()),out.end());
    }
    return true;
}
}
