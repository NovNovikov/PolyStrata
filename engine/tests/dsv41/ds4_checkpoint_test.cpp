#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../../src/dsv41/ds4_checkpoint.hpp"
#include <cassert>
#include <chrono>
#include <iostream>

namespace sc=strata::ds4::semantic;
namespace ck=sc::ck;

// The exact process environment hash used by the native server.
static void set_env(const char* name,const char* value){
#ifdef _WIN32
    assert(SetEnvironmentVariableA(name,value)!=0 || (!value && GetLastError()==ERROR_ENVVAR_NOT_FOUND));
#else
    assert((value?setenv(name,value,1):unsetenv(name))==0);
#endif
}
static void legacy_environment_identity(){
    const char* keys[]={"DS4_LEGACY_EVICTION","DS4_LEGACY_H_QUANT_SERIAL","DS4_LEGACY_POOL_SPIN","DS4_LEGACY_DIAG"};
    for(auto k:keys)set_env(k,nullptr);
    const auto base=sc::environment();
    for(auto k:keys)set_env(k,"0");
    assert(sc::environment()==base);
    for(auto k:keys)set_env(k,"invalid");
    assert(sc::environment()==base);
    set_env(keys[3],"1");
    assert(sc::environment()==base);
    std::set<std::string> identities;
    for(unsigned mask=0;mask<8;++mask){
        for(int i=0;i<3;++i)set_env(keys[i],(mask&(1u<<i))?"1":"0");
        const auto id=sc::environment();
        assert(identities.insert(id).second);
        set_env(keys[3],nullptr);
        assert(sc::environment()==id);
        set_env(keys[3],"1");
    }
    assert(identities.size()==8);
    for(auto k:keys)set_env(k,nullptr);
    assert(sc::environment()==base);
}
static void optional_environment_identity(){
    const char* keys[]={"DS4_DSPARK_HEAD_PREFIX","DS4_CPU_IQ_GATE_FUSE","DS4_CPU_IQ1M_RANGE","DS4_CPU_IQ2S_BATCH"};
    for(auto k:keys)set_env(k,nullptr);
    const auto base=sc::environment();
    for(auto val:{"0","invalid","true","2","01",""}){
        for(auto k:keys)set_env(k,val);
        assert(sc::environment()==base);
    }
    std::set<std::string> identities;
    for(unsigned mask=0;mask<16;++mask){
        for(int i=0;i<4;++i)set_env(keys[i],(mask&(1u<<i))?"1":"0");
        const auto id=sc::environment();
        assert(identities.insert(id).second);
        for(int i=0;i<4;++i)if(!(mask&(1u<<i)))set_env(keys[i],nullptr);
        assert(sc::environment()==id);
    }
    for(auto k:keys)set_env(k,nullptr);
    assert(sc::environment()==base);
}
int main(){
    legacy_environment_identity();
    optional_environment_identity();
    assert(sc::legacy_cache_publication(false));
    assert(!sc::legacy_cache_publication(true));
    const uint64_t gb=1ull<<30;
    assert(sc::payload_fits(3*gb,32*gb,10*gb,30*gb));
    assert(!sc::payload_fits(5*gb,32*gb,10*gb,30*gb));
    assert(!sc::payload_fits(3*gb,32*gb,10*gb,2*gb));
    std::string path="hex:443a2f636163686520706963742e647369";
    assert(sc::decode_path(path)&&path=="D:/cache pict.dsi");
    path="hex:000a";assert(!sc::decode_path(path));
    std::vector<int64_t> marks;bool enabled=false;
    assert(sc::parse_marks("99,62,20,45,30",marks,enabled)&&enabled&&marks.size()==5);
    assert(!sc::parse_marks("1,2,3,4,5,6",marks,enabled));
    assert(!sc::parse_marks("10junk",marks,enabled));
    assert(sc::parse_marks("off",marks,enabled)&&!enabled);
    assert(sc::parse_marks("read",marks,enabled)&&enabled&&marks.empty());
    std::vector<uint16_t> all;
    for(unsigned n=0;n<65536;++n)if((n&0x7f80u)!=0x7f80u)all.push_back(uint16_t(n));
    ck::ImageProjection projection;
    assert(sc::to_projection(all,1,projection));
    std::vector<uint16_t> back;
    assert(sc::from_projection(projection,back)&&back==all);
    std::vector<uint16_t> bad{0x7fc0};
    ck::ImageProjection pbad;assert(!sc::to_projection(bad,1,pbad));

    std::vector<sc::Image> images{{50,10,{1},{2}},{100,11,{3},{4}}};
    const std::string base="exact-model";
    assert(sc::prefix_identity(base,49,images)==sc::prefix_identity(base,49,{}));
    assert(sc::prefix_identity(base,54,images).empty());
    assert(sc::prefix_identity(base,103,images).empty());
    auto changed=images;changed[0].digest[0]=9;
    assert(sc::prefix_identity(base,49,images)==sc::prefix_identity(base,49,changed));
    assert(sc::prefix_identity(base,60,images)!=sc::prefix_identity(base,60,changed));
    auto dir=std::filesystem::temp_directory_path()/("ds4-semantic-test-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::vector<int32_t> ids(180);for(int i=0;i<180;++i)ids[i]=i;
    std::vector<uint8_t> payload(30000);for(size_t i=0;i<payload.size();++i)payload[i]=uint8_t(i*7);
    auto id_at=[&](int n){return sc::prefix_identity(base,n,images);};
    auto produce=[&](uint64_t at,uint8_t* p,size_t n){std::memcpy(p,payload.data()+at,n);return true;};
    auto yes=[] {return true;};
    {
        ck::Store store(dir,32<<20,5);assert(store.ok());
        for(int n:{49,60,88,111,179})assert(store.save(id_at(n),ids.data(),n,payload.size(),{},produce,yes));
        // cancellation cannot publish a sixth state or evict the previous files
        assert(!store.save(id_at(140),ids.data(),140,payload.size(),{},produce,[]{return false;}));
        assert(store.checkpoint_count()==5);
        // >8 independent image sidecars, byte-exact BF16 after restart
        for(int i=0;i<42;++i){
            std::vector<uint8_t> rgb{uint8_t(i),12,33};
            sc::Key key;assert(ck::projection_key(base,rgb,key,yes));
            ck::ImageProjection p;assert(sc::to_projection({0x3f80,uint16_t(i),0x8000},1,p));
            assert(ck::projection_digest(p,rgb,p.digest,yes));
            assert(store.save_projection(key,p,yes));
        }
    }
    {
        ck::Store store(dir,32<<20,5);assert(store.ok());
        for(int i=0;i<42;++i){
            std::vector<uint8_t> rgb{uint8_t(i),12,33};sc::Key key;assert(ck::projection_key(base,rgb,key,yes));
            auto p=store.read_projection(key,rgb,1,yes,true);assert(p);
            std::vector<uint16_t> out;assert(sc::from_projection(*p,out));
            assert((out==std::vector<uint16_t>{0x3f80,uint16_t(i),0x8000}));
        }
        auto edited=ids;edited[117]=-1;
        auto found=store.candidates_by_prefix(edited,0,id_at);
        assert(!found.empty()&&found.front().depth==111);
        std::vector<uint8_t> out(payload.size());
        auto consume=[&](uint64_t at,uint8_t* p,size_t n){std::memcpy(out.data()+at,p,n);return true;};
        assert(store.restore(found.front(),id_at(111),edited.data(),out.size(),consume,yes)&&out==payload);
        edited[61]=-5;
        found=store.candidates_by_prefix(edited,0,id_at);
        assert(!found.empty()&&found.front().depth==60);
        auto changed_id=[&](int n){return sc::prefix_identity(base,n,changed);};
        auto different=store.candidates_by_prefix(edited,0,changed_id);
        assert(!different.empty()&&different.front().depth==49);
        auto other=[&](int n){return sc::prefix_identity("different weights",n,images);};
        assert(store.candidates_by_prefix(edited,0,other).empty());
    }
    {
        auto tight=dir/"tight";
        std::vector<uint8_t> rgb{42,3,7};sc::Key key;assert(ck::projection_key(base,rgb,key,yes));
        ck::ImageProjection p;assert(sc::to_projection(std::vector<uint16_t>(4000,0x3f80),1,p));
        assert(ck::projection_digest(p,rgb,p.digest,yes));
        const auto disk=ck::Store::projection_disk_bytes(p.byte_size());
        const auto ident=id_at(179);const auto name=ck::name_for(ident,ids.data(),179);
        ck::ProjectionProtection keys{ck::Store::projection_file_name(key)};
        {
        ck::Store store(tight,128000,5);assert(store.ok());
        for(int n:{49,60,88,111})assert(store.save(id_at(n),ids.data(),n,payload.size(),{},produce,yes));
        assert(!store.can_admit_projection(p.byte_size(),keys));
        assert(store.reserve_projection_working_set(keys,disk,disk,1,40+ident.size()+179*4+payload.size(),name));
        assert(store.save_projection(key,p,yes,keys));
        assert(store.save(ident,ids.data(),179,payload.size(),{},produce,yes,keys));
        }
        ck::Store reopened(tight,128000,5);assert(reopened.ok());
        auto r=reopened.read_projection(key,rgb,1,yes,true,true);assert(r && r->digest==p.digest);
    }
    {
        const auto txn=dir/"transaction";
        const auto old_id=id_at(49), new_id=id_at(179);
        const auto old_name=ck::name_for(old_id,ids.data(),49), new_name=ck::name_for(new_id,ids.data(),179);
        std::vector<uint8_t> rgb{1,2,3};sc::Key key;assert(ck::projection_key(base,rgb,key,yes));
        ck::ImageProjection p;assert(sc::to_projection(std::vector<uint16_t>(4000,0x3f80),1,p));
        assert(ck::projection_digest(p,rgb,p.digest,yes));
        const auto disk=ck::Store::projection_disk_bytes(p.byte_size());
        ck::ProjectionProtection keys{ck::Store::projection_file_name(key)};
        const auto bytes=40+new_id.size()+179*4+payload.size();
        {
            ck::Store store(txn,128000,1,true);assert(store.ok());
            assert(store.save(old_id,ids.data(),49,payload.size(),{},produce,yes));
            assert(store.begin_image_transaction());
            assert(store.reserve_projection_working_set(keys,disk,disk,1,bytes,new_name));
            assert(!store.has(old_name));
            assert(store.finish_image_transaction(false));
            assert(store.has(old_name)&&!store.has(new_name));
            // Simulate process exit during prepared changes; reopening recovers.
            assert(store.begin_image_transaction());
            assert(store.reserve_projection_working_set(keys,disk,disk,1,bytes,new_name));
            assert(store.save_projection(key,p,yes,keys));
        }
        {
            ck::Store store(txn,128000,1,true);assert(store.ok());
            assert(store.has(old_name)&&!store.has(new_name)&&store.projection_count()==0);
            assert(store.begin_image_transaction());
            assert(store.reserve_projection_working_set(keys,disk,disk,1,bytes,new_name));
            assert(store.save_projection(key,p,yes,keys));
            assert(store.save(new_id,ids.data(),179,payload.size(),{},produce,yes,keys));
            assert(store.finish_image_transaction(true));
            assert(!store.has(old_name)&&store.has(new_name));
        }
        {
            ck::Store store(txn,128000,1,true);assert(store.ok());
            assert(!store.has(old_name)&&store.has(new_name));
            std::filesystem::resize_file(txn/new_name,0);
            assert(!store.has_expected_size(new_name,bytes));
            assert(store.save(new_id,ids.data(),179,payload.size(),{},produce,yes,keys));
            {std::fstream bad(txn/new_name,std::ios::binary|std::ios::in|std::ios::out);bad.put('X');}
            assert(!store.has_expected_size(new_name,bytes));
            assert(store.save(new_id,ids.data(),179,payload.size(),{},produce,yes,keys));
            std::filesystem::resize_file(txn/keys[0],5);
            assert(!store.read_projection(key,rgb,1,yes,true,true));
            assert(store.save_projection(key,p,yes,keys));
            auto v=store.read_projection(key,rgb,1,yes,true,true);assert(v&&v->digest==p.digest);
        }
    }
    {
        // Crash after rollback's atomic rename but halfway through cleanup:
        // ready marker can remain in cleanup-only directory with missing links.
        auto txn=dir/"transaction";
        auto cleanup=txn/".poly-image-committed";
        std::filesystem::create_directory(cleanup);
        {std::ofstream m(cleanup/"ready");m<<"1";}
        ck::Store store(txn,128000,1,true);assert(store.ok());
        const auto ident=id_at(179);assert(store.has(ck::name_for(ident,ids.data(),179)));
        assert(store.projection_count()==1&&!std::filesystem::exists(cleanup));
    }
    std::filesystem::remove_all(dir);
    std::cout<<"DS4 semantic marks, exact BF16, image prefix identity, 42 images/restart, edits and cancellation PASS\n";
}
