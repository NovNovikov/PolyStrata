#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../../src/dsv41/ds4_tail_ram.hpp"
#include "../../src/dsv41/ds4_pool.hpp"
#include <cassert>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

using namespace strata::ds4;
static constexpr size_t step=1024,total=step*8;
struct Device {
    std::vector<uint8_t> vram=std::vector<uint8_t>(total);
    std::vector<uint8_t> backup;
    std::vector<uint8_t> clean=std::vector<uint8_t>(8);
    TailLoan loan;
    bool hidden=false;
    size_t read_bytes=0,write_bytes=0;
    Device(size_t cap):backup(cap){for(size_t i=0;i<total;++i)vram[i]=(i*19+i/101)%251;}
    bool prepare(size_t need,bool fail=false){
        loan=tail_loan(total,step,backup.size(),need);
        const bool ok=tail_backup_steps(loan,step,clean,[&](size_t gpu,size_t host,size_t n){
            assert(gpu+n<=vram.size() && host+n<=backup.size());
            if(fail)return false;
            std::memcpy(backup.data()+host,vram.data()+gpu,n);read_bytes+=n;return true;
        });
        if(!ok)std::fill(clean.begin(),clean.end(),0);
        return ok;
    }
    void mutate(){assert(hidden);std::fill(vram.begin()+loan.b0,vram.end(),0xDE);}
    void restore(){
        if(!hidden)return;
        assert(loan.valid && loan.b0>=loan.backup_base);
        std::memcpy(vram.data()+loan.b0,backup.data()+loan.b0-loan.backup_base,loan.len);
        write_bytes+=loan.len;hidden=false;
    }
    void check_source(const std::vector<uint8_t>& orig,IoQueue& queue,bool cancel=false){
        // A partially overlapped expert must still read all matrix bytes from
        // the rounded backup coverage, including bytes just before scratch.
        const size_t e=loan.cover_b0+13,n=117;
        assert(e>=loan.backup_base && e+n<=vram.size());
        assert(std::memcmp(backup.data()+e-loan.backup_base,orig.data()+e,n)==0);
        std::vector<uint8_t> stage(n,0xF9);
        std::atomic<int> left{1};std::atomic<bool> bad{false},stopped{cancel};
        IoQueue::Job j;
        j.mem=backup.data()+e-loan.backup_base;j.dst=stage.data();j.len=n;
        j.left=&left;j.bad=&bad;j.cancel=&stopped;
        j.fd=j.dfd=os::kBadFd; // no possible file fallback
        queue.push(&j,1);
        while(left.load(std::memory_order_acquire))queue.wait_any(1000);
        assert(bad.load()==cancel);
        if(cancel)assert(std::all_of(stage.begin(),stage.end(),[](uint8_t b){return b==0xF9;}));
        else assert(std::memcmp(stage.data(),orig.data()+e,n)==0);
        assert(queue.direct_bytes()==0 && queue.buffered_bytes()==0);
    }
};
static bool transact(std::vector<Device>& d,size_t need,int fail_prepare=-1,int fail_mutate=-1){
    return strict_tail_transaction(d.size(),
      [&](size_t i){return d[i].prepare(need,int(i)==fail_prepare);},
      [&]{for(auto& x:d)x.hidden=true;},
      [&](size_t i){d[i].mutate();return int(i)!=fail_mutate;},
      [&]{for(auto& x:d)x.restore();});
}
static void tp_numa_bytes(){
    // Gate/up use different synthetic byte strides to exercise independent
    // role offsets; NUMA rows are contiguous, TP member ranges may cross parts.
    for(size_t rowbytes:{size_t(7),size_t(11)})for(size_t nm:{size_t(2),size_t(3),size_t(4)}){
        const size_t nrows=24,ffh=nrows/nm;
        std::vector<uint8_t> matrix(nrows*rowbytes);
        for(size_t i=0;i<matrix.size();++i)matrix[i]=(31*i+5)%251;
        for(size_t parts:{size_t(1),size_t(2)}){
            const size_t part_bytes=nrows*rowbytes/parts;
            std::vector<std::vector<uint8_t>> part(parts);
            for(size_t X=0;X<parts;++X)
                part[X].assign(matrix.begin()+X*part_bytes,matrix.begin()+(X+1)*part_bytes);
            std::vector<uint8_t> stage(matrix.size());
            for(size_t X=0;X<parts;++X)std::memcpy(stage.data()+X*part_bytes,part[X].data(),part_bytes);
            for(size_t m=0;m<nm;++m){
                std::vector<uint8_t> streamed(ffh*rowbytes);
                for(size_t X=0;X<parts;++X){
                    const auto slice=split_rows(nrows,parts,X,m*ffh,ffh);
                    if(slice.n)std::memcpy(streamed.data()+slice.dst*rowbytes,part[X].data()+slice.src*rowbytes,slice.n*rowbytes);
                }
                assert(std::memcmp(streamed.data(),matrix.data()+m*ffh*rowbytes,streamed.size())==0);
                assert(std::memcmp(stage.data()+staged_member_offset(true,m*ffh*rowbytes),streamed.data(),streamed.size())==0);
            }
            assert(strict_pinned_matrix_source(true,true,(int)parts)==(parts==1));
        }
    }
    // Down: complete rows on each NUMA part; each TP member takes the
    // same column byte slice from each row, never part 0 twice.
    constexpr size_t rows=10,dr=24,dh=8,parts=2,nr=rows/parts;
    std::vector<uint8_t> down(rows*dr);
    for(size_t i=0;i<down.size();++i)down[i]=(13*i+9)%251;
    for(size_t m=0;m<3;++m){
        std::vector<uint8_t> out(rows*dh);
        for(size_t X=0;X<parts;++X)for(size_t row=0;row<nr;++row)
            std::memcpy(out.data()+(X*nr+row)*dh,down.data()+X*nr*dr+row*dr+m*dh,dh);
        for(size_t r=0;r<rows;++r)assert(std::memcmp(out.data()+r*dh,down.data()+r*dr+m*dh,dh)==0);
    }
    assert(!strict_pinned_matrix_source(false,true,1));
    assert(strict_pinned_matrix_source(true,false,2));
    assert(staged_member_offset(false,99)==0);
    assert(split_rows(10,3,0,0,1).n==0);
    assert(fill_status(true,false)==FillStatus::ready);
    assert(fill_status(false,true)==FillStatus::pending);
    assert(fill_status(false,false)==FillStatus::error);
    for(int tp:{1,2,4})for(bool threads:{false,true}){
        assert(!strict_peer_threaded(true,threads,tp));
        assert(strict_peer_threaded(false,threads,tp)==(threads||tp>1));
    }
    assert(strict_drain_permitted(true,0));
    assert(!strict_drain_permitted(true,1));
    assert(!strict_drain_permitted(false,0)); // last event raced the timeout; no table flush occurred
    assert(!strict_drain_permitted(false,1));
}
int main(){
    tp_numa_bytes();
    assert(tail_whole_steps(total,step,3*step+7)==3*step);
    assert(tail_after_reclaim(total,step,total,1)==total-step);
    assert(tail_after_reclaim(total,step,total,step+1)==total-2*step);
    assert(tail_after_reclaim(total,step,total,total)==0);
    assert(!tail_loan(total,step,0,20).valid);
    assert(!tail_loan(total,step,total,total-255).valid);
    assert(tail_loan(total,step,2*step,2*step).valid);
    assert(!tail_loan(total,step,2*step,2*step+1).valid);
    auto scratch=[](int t){return size_t(t)*4;};
    assert(tail_chunk_limit(2048,total,step,2*step,scratch)==512);
    assert(tail_chunk_limit(2048,total,step,0,scratch)==0);
    assert(tail_chunk_limit(129,total,step,step,scratch)==129);
    assert(own_chunk_limit(2048,2*step,scratch)==512);
    assert(own_chunk_limit(2048,0,scratch)==0);
    assert(own_chunk_limit(129,step,scratch)==129);
    std::vector<Device> d;d.emplace_back(3*step);d.emplace_back(2*step);
    IoQueue queue(2);
    for(int round=0;round<6;++round){
        // Same/edited prompts, cancellation and repeated decode with DSpark,
        // whose experts may land/change before the next long prompt.
        const auto old0=d[0].vram,old1=d[1].vram;
        const size_t b0=d[0].read_bytes,b1=d[1].read_bytes;
        assert(transact(d,1300));
        d[0].check_source(old0,queue);d[1].check_source(old1,queue,round==3);
        for(auto& x:d)x.restore();
        assert(d[0].vram==old0 && d[1].vram==old1);
        if(round==0){assert(d[0].read_bytes-b0==2*step);assert(d[1].read_bytes-b1==2*step);}
        if(round==1){assert(d[0].read_bytes==b0 && d[1].read_bytes==b1);}
        if(round>=2){assert(d[0].read_bytes-b0==step);assert(d[1].read_bytes==b1);}
        if(round>=1){d[0].vram[7*step+33]^=0x5C;d[0].clean[7]=0;}
    }
    const auto old0=d[0].vram,old1=d[1].vram;
    d[1].clean[7]=0;
    assert(!transact(d,1300,1)); // second device fails backup: no mutation
    assert(!d[0].hidden && !d[1].hidden&&d[0].vram==old0&&d[1].vram==old1);
    assert(!transact(d,1300,-1,1)); // partial mutation: rollback all
    assert(!d[0].hidden && !d[1].hidden&&d[0].vram==old0&&d[1].vram==old1);
    assert(transact(d,1300)); // following request succeeds
    for(auto& x:d)x.restore();
    assert(d[0].vram==old0&&d[1].vram==old1);
    // Capacity zero or too small never exposes borrowed VRAM; vision can take
    // a small backed loan but larger loans must refuse before mutation.
    std::vector<Device> v;v.emplace_back(step);
    assert(!transact(v,2*step));assert(transact(v,200));v[0].restore();
    std::vector<unsigned long long> table;
    strict_table_append(table,10,100);strict_table_append(table,20,200);
    strict_table_append(table,10,0); // adopted then evicted in one tick
    assert((table==std::vector<unsigned long long>{10,0,20,200}));
    strict_table_append(table,10,300); // remapped in same tick
    assert((table==std::vector<unsigned long long>{10,300,20,200}));
    assert(strict_table_batch_fits(2*8192,8192));
    assert(!strict_table_batch_fits(2*8193,8192));
    assert(!strict_table_batch_fits(3,8192));
    int calls=0;
    assert(!strict_publish_pair([]{return false;},[&](int){++calls;return true;}));assert(calls==0);
    assert(!strict_publish_pair([]{return true;},[&](int i){++calls;return i!=0;}));assert(calls==1);
    calls=0;
    assert(!strict_publish_pair([]{return true;},[&](int i){++calls;return i==0;}));assert(calls==2);
    calls=0;
    assert(strict_publish_pair([]{return true;},[&](int){++calls;return true;}));assert(calls==2);
    assert(tail_needed_backing(total,step,3*step,1300)==2*step);
    assert(tail_needed_backing(total,step,step,1300)==0);
    assert(tail_needed_backing(total,step,3*step,200)==step);
    assert(!strict_swap_publish(false,true,1));
    assert(!strict_swap_publish(true,false,1));
    assert(!strict_swap_publish(true,true,-1));
    assert(strict_swap_publish(true,true,6));
    std::cout<<"strict RAM tail: partial/zero capacity, repeated loans, dirty step, vision bounds, two-device backup and mutation failures, rollback and swap publication PASS\n";
}
