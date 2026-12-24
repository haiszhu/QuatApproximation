// The fused translation run backwards. See qa16_cuda_backward_r64.
// Include only from quaternion_edge_integrands.cu, after quaternion_fused_edge.cuh.
namespace qa16_backward {
using namespace qa16_fused;
constexpr int sources=136, translated=8*153, team=32;
constexpr int primary_fields=4+3*slp_width;

// One term of a coefficient's sum over the translated rows. The factor is that
// of the real component. The other three have the opposite sign. source is set
// on the last term of each coefficient. scale is d+1 for displacement degree d.
struct Term {
    double factor;
    short row, mode, source, scale;
};
struct Entry {
    double factor;
    int moment;
};

std::vector<Term> schedule(bool slp,int &depth)
{
    const auto raw=translation(slp);
    std::vector<std::vector<Term>> list(sources);
    for(int row=0;row<int(raw.size());++row)
        for(auto t:raw[row]) {
            const int input=t.index-(slp ? inputs:0);
            if(input%4) continue;
            int degree=0;
            while((degree+1)*(degree+1)<=t.mode) ++degree;
            list[input/4].push_back({t.factor,short(row),short(t.mode),-1,short(degree+1)});
        }
    // Give each lane whole coefficients, the longest first to the shortest lane.
    std::vector<int> order(sources);
    for(int j=0;j<sources;++j) order[j]=j;
    std::stable_sort(order.begin(),order.end(),[&](int a,int b){return list[a].size()>list[b].size();});
    std::vector<std::vector<Term>> lane(team);
    for(int j:order) {
        list[j].back().source=short(j);
        auto &dst=*std::min_element(lane.begin(),lane.end(),[](const auto &a,const auto &b){return a.size()<b.size();});
        dst.insert(dst.end(),list[j].begin(),list[j].end());
    }
    depth=0;
    for(const auto &l:lane) depth=std::max(depth,int(l.size()));
    std::vector<Term> terms(size_t(depth)*team,Term{0,0,0,-1,1});
    for(int l=0;l<team;++l)
        for(size_t i=0;i<lane[l].size();++i) terms[i*team+l]=lane[l][i];
    return terms;
}

// Row r of the result lists the moments that act on field r along one axis.
// These are the transposes of linear_gradient() and pack_gradient().
std::vector<std::vector<Entry>> along(int axis)
{
    std::vector<std::vector<Entry>> rows(fields);
    const double s=std::sqrt(0.5), unit[3]={1,-s,s};
    const int a=(axis+1)%3,b=(axis+2)%3;
    for(int i=0;i<3;++i) rows[4+3*axis+i].push_back({unit[axis],i});
    rows[4+3*b+a].push_back({unit[b],3});
    rows[4+3*a+b].push_back({-unit[a],3});
    for(int l=2;l<=15;++l) for(int p=0;p<=l;++p) for(int imag=0;imag<(p ? 2:1);++imag) {
        const int dst=l*l-1+(p ? 2*p-1+imag:0);
        auto add=[&](int order,int im,double factor) {
            const int src=(l-1)*(l-1)-1+(order ? 2*order-1+im:0);
            for(int i=0;i<3;++i) rows[4+3*dst+i].push_back({factor/(l-1),4+3*src+i});
        };
        if(!axis) {
            if(p<l) add(p,imag,std::sqrt(double(l*l-p*p)));
            continue;
        }
        const int part=axis==1 ? imag:!imag;
        if(p+1<l) {
            const double u=(p ? 0.5:1.0)*std::sqrt(double((l-p)*(l-p-1)));
            add(p+1,part,axis==1 || imag ? u:-u);
        }
        if(p && (part==0 || p>1)) {
            const double v=0.5*std::sqrt(double((l+p)*(l+p-1)));
            add(p-1,part,axis==2 && imag ? v:-v);
        }
    }
    return rows;
}

// Sparse maps from the moments to the translated rows, one per right-hand side.
std::vector<std::vector<std::vector<Entry>>> right_hand_sides(int kind)
{
    std::vector<Row> identity(translated);
    for(int i=0;i<translated;++i) identity[i].push_back({i,0,1.0});
    const auto rows=compose(identity);
    using Side=std::vector<std::vector<Entry>>;
    auto direct=[&](int first) {
        Side side(translated);
        for(int r=0;r<fields;++r)
            for(auto t:rows[r]) side[t.index].push_back({t.factor,first+r});
        return side;
    };
    std::vector<Side> result{direct(0)};
    if(kind==QA16_BACKWARD_SLP) {
        result.push_back(direct(primary_fields));
        slp_values([&](int field,int row,double sign) { result[1][row].push_back({sign,field}); });
    }
    if(kind==QA16_BACKWARD_DLPN) for(int axis=0;axis<3;++axis) {
        result.push_back(direct(fields*(axis+1)));
        const auto derivative=along(axis);
        Side side(translated);
        for(int r=0;r<fields;++r)
            for(auto t:rows[r]) for(auto e:derivative[r])
                side[t.index].push_back({t.factor*e.factor,e.moment});
        result.push_back(std::move(side));
    }
    return result;
}

struct Tables {
    double2 *recurrence;
    int *offsets;
    Entry *entries;
    Term *terms[2];
    int depth[2];
};

// One warp owns one pair. Each lane owns whole coefficients.
template<int kind>
__global__ void translate(Tables table,const double *tx,const double *moments,double *w)
{
    constexpr bool slp=kind==QA16_BACKWARD_SLP, dlpn=kind==QA16_BACKWARD_DLPN;
    constexpr int sets=dlpn ? 4:slp ? 2:1;
    constexpr int length=dlpn ? 4*fields:slp ? primary_fields+fields:fields;
    __shared__ double H[slp ? 292:width], A[dlpn ? 2:1][translated];
    const size_t pair=blockIdx.x;
    const int lane=threadIdx.x;
    moments+=pair*length;
    w+=pair*sets*inputs;
    if(lane<(slp ? 17:16)) displacement<slp>(tx+3*pair,table.recurrence,lane,H);
    int side=0;
    #pragma unroll 1
    for(int set=0;set<sets;++set) {
        const int parts=dlpn && set ? 2:1;
        #pragma unroll 1
        for(int part=0;part<parts;++part,++side) {
            const int *offsets=table.offsets+side*translated;
            #pragma unroll 1
            for(int row=lane;row<translated;row+=team) {
                double sum=0;
                for(int i=offsets[row];i<offsets[row+1];++i) {
                    const Entry e=table.entries[i];
                    sum+=e.factor*moments[e.moment];
                }
                A[part][row]=sum;
            }
        }
        __syncthreads();
        const Term *terms=table.terms[slp && set]+lane;
        const int depth=table.depth[slp && set];
        double sum[4]={};
        #pragma unroll 1
        for(int i=0;i<depth;++i) {
            const Term t=terms[size_t(i)*team];
            const double f=t.factor*H[t.mode];
            #pragma unroll
            for(int c=0;c<4;++c) {
                double a=A[0][t.row+2*c];
                if constexpr(dlpn) if(parts==2) a+=t.scale*A[1][t.row+2*c];
                sum[c]+=f*a;
            }
            if(t.source>=0) {
                #pragma unroll
                for(int c=0;c<4;++c) {
                    w[set*inputs+4*t.source+c]=c ? -sum[c]:sum[c];
                    sum[c]=0;
                }
            }
        }
        __syncthreads();
    }
}
} // namespace qa16_backward

struct qa16_cuda_backward_plan {
    int kind;
    qa16_backward::Tables table{};
};

extern "C" cudaError_t qa16_cuda_backward_destroy(qa16_cuda_backward_plan *plan)
{
    if(!plan) return cudaSuccess;
    cudaError_t err=cudaSuccess;
    const auto &t=plan->table;
    for(void *p:{(void*)t.recurrence,(void*)t.offsets,(void*)t.entries,(void*)t.terms[0],(void*)t.terms[1]})
        if(p) {
            const cudaError_t status=cudaFree(p);
            if(err==cudaSuccess) err=status;
        }
    delete plan;
    return err;
}

extern "C" cudaError_t qa16_cuda_backward_create(qa16_cuda_backward_plan **out,int kind)
{
    using namespace qa16_backward;
    if(!out) return cudaErrorInvalidValue;
    *out=nullptr;
    if(kind<QA16_BACKWARD_DLP || kind>QA16_BACKWARD_DLPN) return cudaErrorInvalidValue;
    auto plan=new (std::nothrow) qa16_cuda_backward_plan{kind};
    if(!plan) return cudaErrorMemoryAllocation;
    cudaError_t err;
    try {
        std::vector<int> offsets{0};
        std::vector<Entry> entries;
        for(const auto &side:right_hand_sides(kind))
            for(const auto &row:side) {
                // Several fields reach a translated row from the same moment.
                std::vector<Entry> merged;
                for(auto e:row) {
                    auto it=std::find_if(merged.begin(),merged.end(),[&](auto m){return m.moment==e.moment;});
                    if(it==merged.end()) merged.push_back(e);
                    else it->factor+=e.factor;
                }
                entries.insert(entries.end(),merged.begin(),merged.end());
                offsets.push_back(int(entries.size()));
            }
        auto &t=plan->table;
        err=copy_table(&t.recurrence,recurrence());
        if(err==cudaSuccess) err=copy_table(&t.offsets,offsets);
        if(err==cudaSuccess) err=copy_table(&t.entries,entries);
        for(int slp=0;slp<=(kind==QA16_BACKWARD_SLP);++slp)
            if(err==cudaSuccess) err=copy_table(&t.terms[slp],schedule(slp,t.depth[slp]));
        if(err==cudaSuccess) err=cudaStreamSynchronize(nullptr);
    } catch(const std::bad_alloc &) {
        err=cudaErrorMemoryAllocation;
    }
    if(err!=cudaSuccess) {
        qa16_cuda_backward_destroy(plan);
        return err;
    }
    *out=plan;
    return cudaSuccess;
}

extern "C" cudaError_t qa16_cuda_backward_r64(const qa16_cuda_backward_plan *plan,int pairs,
    const double *tx,const double *moments,double *w,cudaStream_t stream)
{
    using namespace qa16_backward;
    if(!plan || pairs<0) return cudaErrorInvalidValue;
    if(!pairs) return cudaSuccess;
    if(!tx || !moments || !w) return cudaErrorInvalidValue;
    const auto kernel=plan->kind==QA16_BACKWARD_SLP ? translate<QA16_BACKWARD_SLP> :
                      plan->kind==QA16_BACKWARD_DLPN ? translate<QA16_BACKWARD_DLPN> : translate<QA16_BACKWARD_DLP>;
    kernel<<<pairs,team,0,stream>>>(plan->table,tx,moments,w);
    return cudaGetLastError();
}
