#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::ds4 {
// Optional expert registration is a consumer of otherwise unused page-lock
// capacity, not a prerequisite for correctness. The startup phase gives all
// permanent operational allocations priority over it.
template<class Required, class Optional>
bool host_pin_priority(Required required, Optional optional) {
    return required() && optional();
}
// File-backed restore already supports fewer readers (including none).
// Reserving their staging before optional expert pins must keep that contract.
template<class Allocate>
size_t pin_best_effort(size_t wanted,Allocate alloc) {
    size_t n=0;
    for(;n<wanted;++n)if(!alloc())break;
    return n;
}
inline bool pin_within_cap(double cap_gb, double used_gb, size_t bytes) {
    return !(cap_gb > 0) || used_gb + double(bytes) / 1e9 <= cap_gb;
}
// A partial registration is useful where mapped expert pulls can use the
// unregistered chunks through the existing staging. Stop on the first failure
// or cap, in the caller's profile order.
template<class Register>
void pin_ranked(const std::vector<size_t>& order,const std::vector<size_t>& bytes,
                double cap_gb,std::vector<char>& owned,Register reg) {
    double gb=0;
    for(size_t c:order) {
        if(!pin_within_cap(cap_gb,gb,bytes[c]) || !reg(c))break;
        owned[c]=1;
        gb+=double(bytes[c])/1e9;
    }
}
// Roll back every successfully registered chunk. Retain ownership on failed
// unregister so destruction can retry and callers cannot publish an all-pin.
template<class Unregister>
bool rollback_pins(std::vector<char>& owned,Unregister unreg) {
    bool ok=true;
    for(size_t c=0;c<owned.size();++c)if(owned[c]==1) {
        if(unreg(c))owned[c]=0;
        else ok=false;
    }
    return ok;
}
}
