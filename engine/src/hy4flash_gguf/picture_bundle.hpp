#pragma once
// Shared CPU-testable production reader for normalized native GENI bundles.
#include "strata/hy4flash_gguf/vision.hpp"
#include "../glimmer/glimmer_projection_cache.hpp"
#include <fstream>
#include <cstring>
#include <stdexcept>
namespace strata::hy4_flash::picture_bundle {
namespace cp=strata::glimmer::checkpoint;
struct Picture {
    int start,width,height;
    uint64_t offset;
    int rows() const { return height / 32 * (width / 32 + 1); }
    size_t bytes() const {return size_t(width)*height*3;}
};

template<class T> T read(std::istream& in) {
    T value;
    if(!in.read(reinterpret_cast<char*>(&value),sizeof(value)))throw std::runtime_error("truncated picture bundle");
    return value;
}
inline std::vector<Picture> pictures(std::ifstream& in,const std::vector<int32_t>& ids,const VisionPoll& poll) {
    in.seekg(0,std::ios::end);
    const auto file_size=in.tellg();
    in.seekg(0);
    char magic[4];
    if(!in.read(magic,4)||std::memcmp(magic,"DSI1",4))throw std::runtime_error("invalid picture bundle");
    const int count=read<int32_t>(in);int end=0,total=0;
    if(count<1||size_t(count)>ids.size())throw std::runtime_error("invalid picture count");
    std::vector<Picture> result;
    result.reserve(count);
    for(int i=0;i<count;++i) {
        if(poll&&!poll())throw std::runtime_error("cancelled");
        const auto start=read<int64_t>(in);
        const int width=read<int32_t>(in),height=read<int32_t>(in);
        if(start<end||start>=int64_t(ids.size())||width<32||height<32||width%32||height%32||
           int64_t(width)*height>4194304)throw std::runtime_error("invalid picture dimensions or position");
        const auto off=in.tellg();
        if(off<0||file_size<off)throw std::runtime_error("truncated picture bundle");
        Picture p{int(start),width,height,uint64_t(off)};
        if(p.rows()>=int64_t(ids.size())-start||p.bytes()>uint64_t(file_size-off))
            throw std::runtime_error("image span or pixels exceed prompt/bundle");
        end=p.start+p.rows();
        if(!std::all_of(ids.begin()+start,ids.begin()+end,[](int id){return id==120120;}))
            throw std::runtime_error("invalid image placeholder span");
        total+=p.rows();
        in.seekg(std::streamoff(p.bytes()),std::ios::cur);
        if(!in)throw std::runtime_error("truncated picture pixels");
        result.push_back(p);
    }
    if(std::count(ids.begin(),ids.end(),120120)!=total || in.tellg()!=file_size)
        throw std::runtime_error("picture bundle and prompt disagree");
    return result;
}

inline bool source(std::ifstream& in,const Picture& p,std::vector<uint8_t>& bytes,std::string& err) {
    bytes.resize(8+p.bytes());
    std::memcpy(bytes.data(),&p.width,4);std::memcpy(bytes.data()+4,&p.height,4);
    in.clear();in.seekg(std::streamoff(p.offset));
    if(!in.read(reinterpret_cast<char*>(bytes.data()+8),std::streamsize(p.bytes()))) {
        err="truncated or changed normalized pixels";return false;
    }
    return true;
}
template<class Encoder>
bool prepare(cp::ProjectionCache& cache,std::ifstream& in,const std::vector<Picture>& images,
             const std::string& context,int dim,const std::string& dir,uint64_t disk_bytes,size_t disk_count,
             cp::Store* borrowed,const VisionPoll& poll,Encoder&& encode,uint64_t ram,uint64_t scratch,
             bool write_disk,bool retain,std::vector<cp::PreparedImageProjection>& out,
             cp::ProjectionPreparation& stats,std::string& error) {
    const auto reader=[&](size_t index,std::vector<uint8_t>& bytes,std::string& err){return source(in,images[index],bytes,err);};
    if(!cp::prepare_projection_sources(cache,context,dim,std::filesystem::u8path(dir),disk_bytes,disk_count,
       images.size(),reader,out,stats,error,poll,std::forward<Encoder>(encode),ram,scratch,write_disk,retain,borrowed,true,true))return false;
    for(size_t p=0;p<images.size();++p) {
        const auto& src=images[p];auto& image=out[p];
        if(image.span.end-image.span.begin!=src.rows()||image.grid_x!=src.width/32+1||image.grid_y!=src.height/32) {
            error="normalized image and cached projection geometry mismatch";return false;
        }
        image.span.begin=src.start; image.span.end=src.start+src.rows();
    }
    return true;
}
template<class Use>
void overlaps(const std::vector<cp::PreparedImageProjection>& images,int base,int count,Use&& use) {
    for(const auto& image:images) {
        const int lo=std::max(base,image.span.begin),hi=std::min(base+count,image.span.end);
        if(lo<hi)use(image,lo,hi);
    }
}
struct Layout {
    std::vector<int> axes;
    std::vector<uint8_t> mask;
    ImageSpans spans;
    int delta=0,total=0;
};
inline Layout layout(int n,const std::vector<Picture>& images,const std::vector<cp::PreparedImageProjection>& prepared) {
    Layout out;out.axes.resize(3*size_t(n));out.mask.assign(n,0);
    int i=0,pos=0;
    auto text_until=[&](int end){for(;i<end;++i,++pos)out.axes[i]=out.axes[n+i]=out.axes[2*n+i]=pos;};
    for(size_t p=0;p<images.size();++p) {
        const auto& src=images[p];const auto& im=prepared[p];
        out.spans.push_back({im.span.begin,im.span.end,im.span.digest});
        text_until(src.start);
        const int cols=src.width/32+1;
        for(int j=0;j<src.rows();++j,++i) {
            out.axes[i]=pos;out.axes[n+i]=pos+j/cols;out.axes[2*n+i]=pos+j%cols;out.mask[i]=1;
        }
        pos+=std::max(cols,src.height/32);out.total+=src.rows();
    }
    text_until(n);out.delta=pos-n;return out;
}
} // namespace strata::hy4_flash::picture_bundle
