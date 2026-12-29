#include "strata/hy4flash_gguf/vision.hpp"
#include "vision_weights.hpp"
#include <chrono>
#include <sstream>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
using namespace strata;
using namespace strata::hy4_flash;
namespace vw=strata::hy4_flash::vision_weights;
namespace {
void require(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
template<class T> void put(std::ostream& out,T value){out.write(reinterpret_cast<const char*>(&value),sizeof(value));}
void string(std::ostream& out,const std::string& value){put(out,uint64_t(value.size()));out.write(value.data(),value.size());}
struct TensorSpec {std::string name;std::vector<uint64_t> shape;uint32_t type;uint64_t offset=0,bytes=0;uint16_t initial=0;};
void fixture(const std::filesystem::path& path,std::vector<TensorSpec> tensors,bool full) {
    std::ostringstream header(std::ios::binary);
    put(header,uint32_t(0x46554747));put(header,uint32_t(3));put(header,uint64_t(tensors.size()));put(header,uint64_t(full?16:0));
    if(full) {
        auto str=[&](const char* k,const char* v){string(header,k);put(header,uint32_t(8));string(header,v);};
        auto num=[&](const char* k,uint32_t v){string(header,k);put(header,uint32_t(4));put(header,v);};
        str("general.architecture","clip");str("clip.projector_type","hy_v4_flash");
        for(auto [k,v]:std::vector<std::pair<std::string,int>>{{"patch_size",16},{"image_size",2048},{"embedding_length",1152},
             {"block_count",27},{"attention.head_count",16},{"feed_forward_length",4304},{"projection_dim",3072},
             {"spatial_merge_size",2},{"image_min_pixels",4096},{"image_max_pixels",4194304}})
            num(("clip.vision."+k).c_str(),v);
        string(header,"clip.vision.attention.layer_norm_epsilon");put(header,uint32_t(6));put(header,1e-6f);
        string(header,"clip.use_gelu");put(header,uint32_t(7));put(header,uint8_t(1));
        for(auto k:{"clip.vision.image_mean","clip.vision.image_std"}){
            string(header,k);put(header,uint32_t(9));put(header,uint32_t(6));put(header,uint64_t(3));
            for(int i=0;i<3;++i)put(header,0.5f);
        }
    }
    auto data=header.str();
    std::ostringstream tstream(std::ios::binary);uint64_t offset=0;
    for(auto& t:tensors) {
        uint64_t n=1;for(auto d:t.shape)n*=d;
        t.bytes=t.type==8?n/32*34:t.type==0?n*4:n*2;t.offset=offset;offset=(offset+t.bytes+31)/32*32;
        string(tstream,t.name);put(tstream,uint32_t(t.shape.size()));for(auto d:t.shape)put(tstream,d);
        put(tstream,t.type);put(tstream,t.offset);
    }
    data+=tstream.str();data.resize((data.size()+31)/32*32,0);
    std::ofstream out(path,std::ios::binary|std::ios::trunc);out.write(data.data(),data.size());
    // Use sparse zero tensor extents; only nonzero test vectors are written.
    out.seekp(std::streamoff(data.size()+offset-1));put(out,uint8_t(0));
    for(auto& t:tensors)if(t.initial) {
        out.seekp(std::streamoff(data.size()+t.offset));
        for(uint64_t j=0;j<t.bytes/2;++j)put(out,t.initial);
    }
    if(!full) {
        auto it=std::find_if(tensors.begin(),tensors.end(),[](auto& t){return t.name=="q";});
        if(it!=tensors.end()) {
            out.seekp(std::streamoff(data.size()+it->offset));
            for(int b=0;b<3;++b){put(out,uint16_t(b==1?0x3800:0x3c00));for(int q=0;q<32;++q)put(out,int8_t(q-16+b));}
        }
    }
}
}
int main() try {
    const auto root=std::filesystem::temp_directory_path()/("hy4-vision-weights-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(root);
    struct Cleanup{std::filesystem::path dir;~Cleanup(){std::error_code e;std::filesystem::remove_all(dir,e);}} cleanup{root};
    const auto mini=root/"mini.gguf";
    fixture(mini,{{"f16",{4,1},1,0,0,0x3c00},{"bf16",{4,1,1},30,0,0,0x4000},{"q",{48,2,1},8}},false);
    {
        GgufFile g(mini.string());
        auto a=vw::check_tensor(g,"f16",{4},false),b=vw::check_tensor(g,"bf16",{4},false),q=vw::check_tensor(g,"q",{48,2},true);
        require(vw::convert_vector(g.tensor_data(*a.info),4,a.info->type)==std::vector<float>(4,1.f),"FP16 vector shape/values");
        require(vw::convert_vector(g.tensor_data(*b.info),4,b.info->type)==std::vector<float>(4,2.f),"BF16 vector shape/values");
        std::vector<float> x(48);for(int i=0;i<48;++i)x[i]=float(i%7)-3.f;
        for(int row=0;row<2;++row){
            float oracle=0;for(int i=0;i<48;++i){int at=row*48+i,blk=at/32;oracle+=x[i]*float(at%32-16+blk)*(blk==1?0.5f:1.f);}
            require(vw::dot_q8(x.data(),g.tensor_data(*q.info),row*48,48)==oracle,"Q8 exact flattened row dot, crossing scale boundary");
        }
        bool reject=false;try{(void)vw::check_tensor(g,"q",{48,2},false);}catch(...){reject=true;}require(reject,"Q8 vector rejected");
        reject=false;try{(void)vw::check_tensor(g,"f16",{2,2},false);}catch(...){reject=true;}require(reject,"wrong shape rejected");
    }
    // Complete actual CpuWeights loader/forward, with mixed vector formats
    // and flattened Q8 matrices. The all-zero synthetic weights guarantee
    // the output projection equals its explicit bias and newline vector.
    constexpr int h=1152,f=4304,o=3072;
    std::vector<TensorSpec> specs;
    auto vec=[&](std::string n,std::vector<uint64_t> shape,uint32_t type=1,uint16_t v=0){
        if(shape.size()<4)shape.push_back(1);TensorSpec t{std::move(n),std::move(shape),type};t.initial=v;specs.push_back(t);
    };
    auto mat=[&](std::string n,std::vector<uint64_t> shape){
        if(shape.size()<4)shape.push_back(1);specs.push_back({std::move(n),std::move(shape),8});
    };
    mat("v.patch_embd.weight",{16,16,3,h});vec("v.patch_embd.bias",{h},30);
    vec("v.position_embd.weight",{h,128*128},1);
    for(int i=0;i<27;++i){
        auto p="v.blk."+std::to_string(i)+".";
        for(auto n:{"ln1","ln2"}){vec(p+n+".weight",{h},30);vec(p+n+".bias",{h},1);}
        for(auto n:{"attn_q","attn_k","attn_v","attn_out","ffn_up","ffn_down"}){
            uint64_t in=std::string(n)=="ffn_down"?f:h,out=std::string(n)=="ffn_up"?f:h;
            mat(p+n+".weight",{in,out});vec(p+n+".bias",{out},30);
        }
    }
    vec("mm.pre_norm.weight",{h},1);mat("mm.0.weight",{2,2,h,4*h});vec("mm.0.bias",{4*h},30);
    mat("mm.2.weight",{1,1,4*h,o});vec("mm.2.bias",{o},1,0x3c00);vec("v.image_newline",{o},30,0x4000);
    const auto full=root/"mmproj.gguf";fixture(full,specs,true);
    std::string error;auto encoder=make_cpu_vision_encoder(full.string(),error);
    if(!encoder)throw std::runtime_error(error);
    std::vector<uint8_t> rgb(32*32*3,128);std::vector<float> result;
    require(encoder->encode({32,32,rgb.data()},result,error,[]{return true;}),"actual CPU mixed/Q8 image forward");
    require(result.size()==2*o&&std::all_of(result.begin(),result.begin()+o,[](float x){return x==1.f;})&&
        std::all_of(result.begin()+o,result.end(),[](float x){return x==2.f;}),"actual projected bias and newline exact");
    std::puts("Hy4 CPU/GPU common loader: F16/BF16 vector, singleton shape, Q8 cross-row dot, actual CPU Q8 projector PASS");return 0;
} catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
