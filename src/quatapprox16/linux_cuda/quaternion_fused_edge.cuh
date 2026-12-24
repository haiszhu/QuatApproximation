// Internal implementation for the scalar DLP and SLP translation + edge path.
// Include only from quaternion_edge_integrands.cu.
#include <algorithm>
#include <vector>
#include <type_traits>

namespace qa16_fused {
constexpr int inputs=4*136, fields=4+3*255;
// SLP needs values through degree 16 in addition to the 1..15 gradients.
// The degree-zero translation uses displacement modes 0..288, padded to four.
// Start grad(d) on a new warp group so both fields can use the same
// 32-row translation loop and reuse its shared storage independently.
constexpr int slp_width=288, slp_grad=(4+3*slp_width+31)/32*32;
// The two SLP fields are the existing grad(g) - phi(d) and grad(d).
enum class Field { dlp, primary, gradient, slpn, dlpn };
constexpr int slpn_fields=4+4*255;
constexpr int slp_fields=slp_grad+fields;
struct Contribution {
    int index, mode;
    double factor;
};
template<class T> using Pair = std::conditional_t<std::is_same_v<T,double>,double2,float2>;
template<class T> using Quad = std::conditional_t<std::is_same_v<T,double>,double4,float4>;
// One aligned load can fetch the FP32 input index and its scale.
template<class T> struct alignas(8) Weight {
    int input;
    T scale;
};
struct Group {int offset, count;};
struct Map {
    std::vector<Group> groups;
    std::vector<int> offsets;
    std::vector<Weight<double>> weights;
    std::array<double2,153> recurrence{};
    int stride() const { return int(offsets.size())-1; }
};

// Reproduce the DLP signs, axial permutation and factorial ratios of
// locloc_tables and translate_batched. Each entry describes one term
// in a translated real or imaginary quaternion component.
using Row = std::vector<Contribution>;
std::vector<Row> translation(bool slp)
{
    double fact[33]={1}, root[33]={1};
    for (int n=1;n<=32;++n) {
        fact[n]=fact[n-1]*n;
        root[n]=root[n-1]*std::sqrt(double(n));
    }
    auto norm=[&](int n, int p){return 1.0/(root[n-p]*root[n+p]);};
    std::vector<Row> raw(8*153);
    for(int l=slp ? 0 : 1;l<=16;++l) for(int m=0;m<=l;++m) {
        const int row=8*(l*(l+1)/2+l-m);
        for(int n=l;n<=16;++n) {
            const int d=n-l;
            const double ratio=slp ? (l ? fact[l-1]*fact[d]/fact[n] : 1.0)
                                   : (l==1 ? 1.0 : fact[l-2]*fact[d]/fact[n-1]);
            for(int p=1;p<=n;++p) for(int sign : {-1,1}) {
                if(!m && sign==1) continue;
                const int q=p-sign*m, r=std::abs(q);
                if(r>d) continue;
                const int parity=(p-r-m)/2+n+l;
                const double factor=(parity%2 ? -1.0:1.0)*norm(d,q)*norm(l,m)/norm(n,p)*ratio;
                const int h=d*d+2*r;
                for(int c=0;c<4;++c) {
                    const int col=(slp ? inputs : 0)+4*(n*(n-1)/2+p-1)+c;
                    const double v=c==0 ? factor:-factor;
                    if(r) raw[row+2*c].push_back({col,h,q>0 ? v:-v});
                    if(m) raw[row+2*c+1].push_back({col,h-(r!=0),-sign*v});
                }
            }
        }
    }
    return raw;
}

// Precompose the sparse derivative with the translation, once, independently
// of geometry and density. The first four rows give lx, ly, lz and gas.
std::vector<Row> compose(const std::vector<Row> &raw)
{
    std::vector<Row> result(fields);
    auto add=[&](int dst,int src,double scale) {
        if(scale==0) return;
        for(auto t:raw[src]) result[dst].push_back({t.index,t.mode,t.factor*scale});
    };
    const double s=std::sqrt(0.5);
    add(0,8+ci,s); add(0,8+dr,s); add(0,16+ar,1);
    add(1,8+ar,-s); add(1,8+bi,-s); add(1,16+dr,1);
    add(2,8+ai,s); add(2,8+br,-s); add(2,16+cr,-1);
    add(3,8+cr,-s); add(3,8+di,s); add(3,16+br,1);
    for (auto m:transform()) {
        const int k=4+3*m.column, q=8*m.source, v=q+8, w=q-8;
        const double z=m.dz, u=m.up, d=m.down, ui=m.p==1 ? 0.0:u;
        add(k,q+ar,z);    add(k,v+dr,-u);   add(k,v+ci,ui);    add(k,w+dr,d);    add(k,w+ci,d);
        add(k+1,q+dr,z);  add(k+1,v+ar,u);  add(k+1,v+bi,-ui); add(k+1,w+ar,-d); add(k+1,w+bi,-d);
        add(k+2,q+cr,-z); add(k+2,v+br,u);  add(k+2,v+ai,ui);  add(k+2,w+br,-d); add(k+2,w+ai,d);
        if(m.p) {
            add(k+3,q+ai,z);  add(k+3,v+di,-ui); add(k+3,v+cr,-u); add(k+3,w+di,d);  add(k+3,w+cr,-d);
            add(k+4,q+di,z);  add(k+4,v+ai,ui);  add(k+4,v+br,u);  add(k+4,w+ai,-d); add(k+4,w+br,d);
            add(k+5,q+ci,-z); add(k+5,v+bi,ui);  add(k+5,v+ar,-u); add(k+5,w+bi,-d); add(k+5,w+ar,-d);
        }
    }
    return result;
}

// The translated values of d enter the first SLP field. Call
// add(field row, translated row, sign) for each of them.
template<class F> void slp_values(F add)
{
    add(3,int(ar),1);
    for(int c=0;c<3;++c) add(c,br+2*c,-1);
    for(int l=1;l<=16;++l) for(int p=0;p<=l;++p) {
        const int row=8*(l*(l+1)/2+l-p);
        const int k=l*l-1+(p ? 2*p-1 : 0);
        for(int c=0;c<3;++c) {
            add(4+3*k+c,row+br+2*c,-1);
            if(p) add(4+3*(k+1)+c,row+bi+2*c,-1);
        }
    }
}

// Combine the two Green identity terms before projecting on edge nodes.
// The first field is grad(g) - phi(d). The second is grad(d). The constant
// translation row of d subtracts from the tangent term and adds to Omega.
std::vector<Row> slp_rows(std::vector<Row> rows)
{
    const auto raw=translation(true);
    auto grad=compose(raw);
    rows.resize(slp_fields);
    for(int k=0;k<fields;++k) rows[slp_grad+k]=std::move(grad[k]);
    slp_values([&](int dst,int src,double sign) {
        for(auto t:raw[src]) rows[dst].push_back({t.index,t.mode,sign*t.factor});
    });
    return rows;
}

// As in edge_integrand_packed0123, the first three fields are those
// of at. The fourth is the x field of i*at = (-b,a,-d,c). Together
// these determine all three vector components and the cubic remainder.
std::vector<Row> slpn_rows(std::vector<Row> rows)
{
    auto raw=translation(false);
    for(size_t j=0;j<raw.size();j+=4)
        for(int k=0;k<2;++k) {
            std::swap(raw[j+k],raw[j+k+2]);
            for(auto &t:raw[j+k]) t.factor=-t.factor;
        }
    auto left_i=compose(raw);
    std::vector<Row> result(slpn_fields);
    for(int c=0;c<4;++c) result[c]=std::move(rows[c]);
    for(int k=0;k<255;++k) {
        for(int c=0;c<3;++c) result[4+4*k+c]=std::move(rows[4+3*k+c]);
        result[4+4*k+3]=std::move(left_i[4+3*k]);
    }
    return result;
}

// Coefficients of the recurrence in displacement().
std::array<double2,153> recurrence()
{
    std::array<double2,153> table{};
    double diag=1;
    for(int p=0;p<=16;++p) {
        if(p) diag*=std::sqrt(double(2*p-1)/(2*p));
        for(int n=p;n<=16;++n) {
            const double den=std::sqrt(double((n-p)*(n+p)));
            const double a=n==p ? diag : (2*n-1)/den;
            const double b=n<=p+1 ? 0.0 : std::sqrt(double((n+p-1)*(n-p-1)))/den;
            table[n*(n+1)/2+p]=make_double2(a,b);
        }
    }
    return table;
}

Map make_map(bool slp,bool slpn)
{
    Map map;
    auto rows=compose(translation(false));
    if(slp) rows=slp_rows(std::move(rows));
    if(slpn) rows=slpn_rows(std::move(rows));
    map.recurrence=recurrence();
    // A group of 32 consecutive rows shares an inner dimension. Higher
    // output degrees need fewer displacement harmonics. Interleave rows
    // for coalesced warp reads and pad the final group with zero weights.
    map.offsets.push_back(0);
    for(int base=0;base<int(rows.size());base+=32) {
        int depth=0;
        for(int r=base;r<std::min(base+32,int(rows.size()));++r)
            for(auto t:rows[r]) depth=std::max(depth,t.mode+1);
        depth=(depth+3)/4*4;
        map.groups.push_back({map.stride(),depth});
        std::vector<std::vector<Weight<double>>> tmp(32*depth);
        for(int r=base;r<std::min(base+32,int(rows.size()));++r) {
            for(auto t:rows[r]) {
                // Keep four consecutive coefficients of one output in a
                // vector, then interleave those vectors across the warp.
                const int slot=(t.mode/4)*32+(r-base);
                auto &list=tmp[4*slot+t.mode%4];
                auto it=std::find_if(list.begin(),list.end(),[&](auto w){return w.input==t.index;});
                if(it==list.end()) list.push_back({t.index,t.factor});
                else it->scale+=t.factor;
            }
        }
        for(const auto &list:tmp) {
            for(auto w:list) if(w.scale!=0) map.weights.push_back(w);
            map.offsets.push_back(int(map.weights.size()));
        }
    }
    return map;
}

// The two precisions share row groups and sparse indices. Round factors
// only when building the FP32 table. All launches use the same scratch.
struct Layout {
    Group *groups;
    int *offsets;
    int stride;
};
template<class T> struct Values {
    Pair<T> *rec;
    Weight<T> *weights;
};

template<class T>
__device__ __forceinline__ T contract(Layout table, const Weight<T> *weights,
                                        const T *a, int index)
{
    T sum=0;
    for(int i=table.offsets[index];i<table.offsets[index+1];++i) {
        const auto w=weights[i];
        sum+=w.scale*a[w.input];
    }
    return sum;
}

template<int rows, class T>
__device__ __forceinline__ Quad<T> pack_node(const T *h,int i)
{
    const int first=4*(i/rows)*rows+i%rows;
    return {h[first],h[first+rows],h[first+2*rows],h[first+3*rows]};
}

template<bool slp,class T>
__global__ void prepare(Layout table, const Weight<T> *weights, const T *__restrict__ a,
                        T *__restrict__ out,const int *off)
{
    const int patch=blockIdx.y;
    if(off[patch]==off[patch+1]) return;
    const int index=blockIdx.x*blockDim.x+threadIdx.x;
    if(index<table.stride)
        out[size_t(patch)*table.stride+index]=contract(table,weights,a+size_t(patch)*inputs*(slp ? 2 : 1),index);
}

template<int rows,int cols,bool dlpn,class T>
__global__ void pack_nodes(const T *__restrict__ h, Quad<T> *__restrict__ packed,const int *off)
{
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    // The DLPn pack has three additional gradient tables per patch.
    constexpr int vectors=rows*cols/4;
    if(off[i/vectors]==off[i/vectors+1]) return;
    const int dst=dlpn ? i+3*vectors*(i/vectors) : i;
    packed[dst]=pack_node<rows>(h,i);
}

// Lane p generates all degrees n >= p for one displacement. Pack positive
// orders as (real,imag) after the real order-zero term of each degree.
template<bool slp,bool weighted=false,class T, class G>
__device__ __forceinline__ void displacement(const G *tx, const Pair<T> *rec, int p, T *h)
{
    // The negative displacement in harmonic-axis order is (-y,-z,-x).
    // The minus sign of the diagonal recurrence cancels the first two.
    T x=T(tx[1]), y=T(tx[2]), z=-T(tx[0]);
    const T r2=x*x+y*y+z*z;
    T a=1,b=0;
    #pragma unroll
    for(int bit=1;bit<(slp ? 32 : 16);bit*=2) {
        T c=a*x-b*y, d=a*y+b*x;
        if(p&bit) {a=c;b=d;}
        T u=x*x-y*y;
        y=2*x*y; x=u;
    }
    const T diag=rec[p*(p+1)/2+p].x;
    a*=diag; b*=diag;
    T prev_r=0,prev_i=0;
    #pragma unroll 4
    for(int n=p;n<(slp ? 17 : 16);++n) {
        const int k=n*n+2*p;
        h[k-(p!=0)]=weighted ? a*(n+1):a;
        if(p) h[k]=weighted ? b*(n+1):b;
        if(n==(slp ? 16 : 15)) break;
        Pair<T> t=rec[(n+1)*(n+2)/2+p];
        T f=t.x*z, g=t.y*r2;
        T c=f*a-g*prev_r,d=f*b-g*prev_i;
        prev_r=a;prev_i=b;
        a=c;b=d;
    }
}

template<int rows,int cols,class T,int team_size=lanes>
__device__ __forceinline__ void project(const T *b,const Quad<T> *h,int lane,T *fx,T *fy,T *fz)
{
    constexpr int per_lane=(rows+team_size-1)/team_size;
    // Four consecutive xyz triples span three aligned vectors. Accumulate
    // high degree first, in the same order as the scalar loop.
    constexpr int field_unroll=rows==48 ? 8:4;
    #pragma unroll field_unroll
    for(int k=cols-4;k>=0;k-=4) {
        const auto v=reinterpret_cast<const Quad<T>*>(b+4+3*k);
        const Quad<T> p=v[0], q=v[1], r=v[2];
        #pragma unroll
        for(int i=0;i<per_lane;++i) {
            const int node=lane+i*team_size;
            if(node>=rows) continue;
            const Quad<T> a=h[(k/4)*rows+node];
            fx[i]+=a.w*r.y;
            fy[i]+=a.w*r.z;
            fz[i]+=a.w*r.w;
            fx[i]+=a.z*q.z;
            fy[i]+=a.z*q.w;
            fz[i]+=a.z*r.x;
            fx[i]+=a.y*p.w;
            fy[i]+=a.y*q.x;
            fz[i]+=a.y*q.y;
            fx[i]+=a.x*p.x;
            fy[i]+=a.x*p.y;
            fz[i]+=a.x*p.z;
        }
    }
}

template<int rows,Field field,int team_size,class T,class G>
__device__ __forceinline__ void evaluate_field(const T *b, const Quad<T> *h, const G *tx,
    const G *pos,const G *tangent,G *g1,G *g3,G *gas,int lane,const int *slot,const G *cubic)
{
    constexpr int per_lane=(rows+team_size-1)/team_size;
    T fx[per_lane] = {}, fy[per_lane] = {}, fz[per_lane] = {};
    project<rows,field==Field::primary ? slp_width : width,T,team_size>(b,h,lane,fx,fy,fz);
    const G lx=b[0],ly=b[1],lz=b[2];
    if constexpr(field!=Field::gradient) {
        if(!lane) *gas=b[3];
    }
    #pragma unroll
    for (int i = 0; i < per_lane; ++i) {
        const int r = lane+i*team_size;
        if (r >= rows) continue;
        const G x = pos[3*r]-tx[0], y = pos[3*r+1]-tx[1], z = pos[3*r+2]-tx[2];
        const G ax = tangent[3*r], ay = tangent[3*r+1], az = tangent[3*r+2];
        const G xx = x*x, yy = y*y, zz = z*z, xy = x*y, xz = x*z, yz = y*z;
        const G inv = rsqrt(xx+yy+zz);
        const G gx = -(yy+zz)*ax + xy*ay + xz*az;
        const G gy = xy*ax - (xx+zz)*ay + yz*az;
        const G gz = xz*ax + yz*ay - (xx+yy)*az;
        // The SLP first pass leaves the tangent numerator in g1. Add the
        // cross product before scaling, preserving the original sum order.
        if constexpr(field==Field::gradient) {
            const G cross=(y*az-z*ay)*(fx[i]+lx)+(z*ax-x*az)*(fy[i]+ly)+(x*ay-y*ax)*(fz[i]+lz);
            g1[r]=inv*(g1[r]+cross);
        } else {
            const G tangent_term=lx*ax+ly*ay+lz*az;
            g1[r]=field==Field::primary ? tangent_term : inv*tangent_term;
            constexpr int n=rows/3;
            const int id=slot ? slot[r/n] : -1;
            if(id>=0) {
                const auto t=cubic+3*(size_t(id)*n+r%n);
                g3[r]=t[0]*fx[i]+t[1]*fy[i]+t[2]*fz[i];
            } else g3[r]=inv*inv*inv*(gx*fx[i]+gy*fy[i]+gz*fz[i]);
        }
    }
}

// One half warp writes the ordinary modes. Its first lane also generates
// the last sectoral mode and clears the three padding entries for SLP.
template<bool slp,class T,class G>
__device__ __forceinline__ void modes_at(const G *tx,const Pair<T> *rec,int lane,T *h)
{
    displacement<slp>(tx,rec,lane,h);
    if constexpr(slp) if(!lane) {
        displacement<true>(tx,rec,16,h);
        h[289]=h[290]=h[291]=0;
    }
}

// The small layout fits in 48 KiB. It pipelines displacement and
// projection with two half-warps per target.
template<class T,bool slpn> constexpr int tile = std::is_same_v<T,double> ? 4 : slpn ? 9 : 10;
constexpr int wide_tile=8;
template<class T,int batch,bool slp,bool slpn>
struct EdgeTile {
    static constexpr int groups=((slp ? slp_grad : slpn ? slpn_fields : fields)+31)/32;
    T H[batch][slp ? 292 : width];
    // The fitted coefficients are consumed before the first translation.
    union {
        T B[batch][groups*32+4];
        T fit[inputs*(slp ? 2 : 1)];
    };
    static_assert(sizeof(B)>=sizeof(fit));
};

template<class T> constexpr int block_warps = std::is_same_v<T,double> ? 8 : 10;
// Keep one four-fit block per SM on devices with an 80.25 KiB tile.
// Sixteen FP32 targets occupy the same space as eight FP64 targets.
template<class T> constexpr int combine_tile = wide_tile*sizeof(double)/sizeof(T);
// A scalar tile has fewer translated components than a four-fit tile.
// Twenty FP32 targets use 84,800 bytes for DLP and 95,360 bytes for SLP.
template<class T> constexpr int scalar_tile = std::is_same_v<T,double> ? wide_tile:20;
template<class T,int batch> constexpr bool prepare_in_block =
    std::is_same_v<T,double> || batch==scalar_tile<T>;
template<class T,int batch> constexpr int tile_warps =
    batch>block_warps<T> ? batch:block_warps<T>;
// Four waves of 58 FP64 blocks per chunk keep the original workspace cap.
// This is a tuning choice. Other SM counts and arbitrary patch counts work.
template<class T> constexpr int chunk_size(int order) {
    if constexpr(std::is_same_v<T,double>) return 232;
    return order==16 ? 576 : 512;
}

// Leave the four fields uncontracted for interpolation at complex roots.
template<int rows,int team_size,int unroll_nodes,class T>
__device__ __forceinline__ void project0123(const T *b,const Quad<T> *h,
                                             T *out,T *linear,int lane)
{
    if(lane<4) linear[lane]=b[lane];
    constexpr int per_lane=(rows+team_size-1)/team_size;
    Quad<T> f[per_lane]={};
    #pragma unroll unroll_nodes
    for(int k=width-4;k>=0;k-=4) {
        #pragma unroll
        for(int i=0;i<per_lane;++i) {
            const int node=lane+i*team_size;
            if(node>=rows) continue;
            const auto v=h[k/4*rows+node];
            const T a[]={v.x,v.y,v.z,v.w};
            #pragma unroll
            for(int r=3;r>=0;--r) {
                if(k+r==255) continue;
                const auto q=reinterpret_cast<const Quad<T>*>(b+4)[k+r];
                f[i].x+=a[r]*q.x;
                f[i].y+=a[r]*q.y;
                f[i].z+=a[r]*q.z;
                f[i].w+=a[r]*q.w;
            }
        }
    }
    #pragma unroll
    for(int i=0;i<per_lane;++i) {
        const int node=lane+i*team_size;
        if(node<rows) reinterpret_cast<Quad<T>*>(out)[node]=f[i];
    }
}

// In translation(), a term from input degree n to degree l>=2 carries
// (l-2)! (n-l)! / (n-1)!. Differentiating its displacement harmonic instead
// of the degree-(l+1) term's edge harmonic changes the scale by (n-l)/(l-1).
// The degree-(l+1) displacement has degree d=n-l-1. Thus the same DLP
// translation with H_d multiplied by d+1 serves all three derivatives.
// The edge gradient supplies the factor 1/(l-1). For the special linear
// row l=1 the ratio is simply n-1, already supplied by d+1.
//
// Packed negative-order real harmonics. k is the degree-major index
// including degree zero, which is absent from the edge input. For l>=2
// form grad(Y_l)/(l-1) from degree l-1. Degree one is handled in linear.
template<int rows,class T>
__device__ __forceinline__ void pack_gradient(const T *h, Quad<T> *packed,int i)
{
    const int node=i%rows, k0=4*(i/rows)+1;
    T x[4]={},y[4]={},z[4]={};
    #pragma unroll
    for(int q=0;q<4;++q) {
        const int k=k0+q;
        if(k<4 || k>=width) continue;
        const int l=int(sqrtf(float(k))), m=k-l*l, p=(m+1)/2;
        const bool imag=p && !(m%2);
        const int j=(l-1)*(l-1)-1;
        const T inv=T(1)/T(l-1);
        auto read=[&](int order,bool im) {
            return h[(j+(order ? 2*order-1+int(im):0))*rows+node];
        };
        if(p<l) x[q]=inv*sqrt(T(l*l-p*p))*read(p,imag);
        if(p+1<l) {
            const T u=inv*(p?T(.5):T(1))*sqrt(T((l-p)*(l-p-1)));
            y[q]=u*read(p+1,imag);
            z[q]=(imag?u:-u)*read(p+1,!imag);
        }
        if(p) {
            const T v=inv*T(.5)*sqrt(T((l+p)*(l+p-1)));
            if(!imag || p>1) y[q]-=v*read(p-1,imag);
            if(imag || p>1) z[q]+=(imag?v:-v)*read(p-1,!imag);
        }
    }
    packed[3*(i/rows)*rows+node]={x[0],x[1],x[2],x[3]};
    packed[(3*(i/rows)+1)*rows+node]={y[0],y[1],y[2],y[3]};
    packed[(3*(i/rows)+2)*rows+node]={z[0],z[1],z[2],z[3]};
}

// The degree-one basis is (x,-y/sqrt(2),z/sqrt(2)). In compose()'s
// component convention, grad(gas) = -curl(L). This recovers the three
// scalar rows from the same degree-one vector coefficients.
template<class T>
__device__ __forceinline__ void linear_gradient(const T *b,T *linear,int lane)
{
    if(lane>=12) return;
    const int c=lane/4,component=lane%4;
    auto d=[&](int axis,int i){
        const T s=T(0.7071067811865475244);
        return (axis==0 ? T(1) : axis==1 ? -s:s)*b[4+3*axis+i];
    };
    const int a=(c+1)%3,k=(c+2)%3;
    linear[lane+4]=component==3 ? d(k,a)-d(a,k) : d(c,component);
}

template<int rows,int nb,int tile_nodes,int ntargets,class T>
__device__ __forceinline__ void project_gradient(const T (*b)[nb],const Quad<T> *h,
    const T *tx,const T *sx,const T *ds,T *dot,T *linear,int lane,int count,
    const int *slot,const T *cubic)
{
    constexpr int nn=(rows+tile_nodes-1)/tile_nodes;
    T bx[ntargets][nn],by[ntargets][nn],bz[ntargets][nn];
    T fx[ntargets][nn]={},fy[ntargets][nn]={},fz[ntargets][nn]={};
    #pragma unroll
    for(int t=0;t<ntargets;++t) {
        if(t<count) linear_gradient(b[t],linear+16*t,lane);
        #pragma unroll
        for(int i=0;i<nn;++i) {
            int j=lane+i*tile_nodes;
            if(j>=rows) continue;
            constexpr int n=rows/3;
            const int id=slot && t<count ? slot[3*t+j/n] : -1;
            if(id>=0) {
                const auto a=cubic+3*(size_t(id)*n+j%n);
                bx[t][i]=a[0]; by[t][i]=a[1]; bz[t][i]=a[2];
                continue;
            }
            const auto v=tx+3*(t<count ? t:0);
            const T x=sx[3*j]-v[0],y=sx[3*j+1]-v[1],z=sx[3*j+2]-v[2];
            const T *d=ds+3*j;
            bx[t][i]=-(y*y+z*z)*d[0]+x*y*d[1]+x*z*d[2];
            by[t][i]=x*y*d[0]-(x*x+z*z)*d[1]+y*z*d[2];
            bz[t][i]=x*z*d[0]+y*z*d[1]-(x*x+y*y)*d[2];
        }
    }
    // Contract b with each three-component coefficient first. Reuse
    // this scalar for dx,dy,dz and reuse the packed gradients across t.
    const auto *grad=h+rows*width/4;
    constexpr int unroll=sizeof(T)==8 ? (rows==48 ? 2:1):1;
    #pragma unroll unroll
    for(int k=width-4;k>=0;k-=4) {
        #pragma unroll
        for(int i=0;i<nn;++i) {
            const int j=lane+i*tile_nodes;
            if(j>=rows) continue;
            const auto g=grad+3*(k/4)*rows+j;
            const auto gx=g[0],gy=g[rows],gz=g[2*rows];
            #pragma unroll
            for(int t=0;t<ntargets;++t) {
                const auto v=reinterpret_cast<const Quad<T>*>(b[t]+4+3*k);
                const Quad<T> p=v[0],q=v[1],r=v[2];
                const T x=bx[t][i],y=by[t][i],z=bz[t][i];
                const T a3=x*r.y+y*r.z+z*r.w, a2=x*q.z+y*q.w+z*r.x;
                const T a1=x*p.w+y*q.x+z*q.y, a0=x*p.x+y*p.y+z*p.z;
                fx[t][i]+=a3*gx.w; fx[t][i]+=a2*gx.z; fx[t][i]+=a1*gx.y; fx[t][i]+=a0*gx.x;
                fy[t][i]+=a3*gy.w; fy[t][i]+=a2*gy.z; fy[t][i]+=a1*gy.y; fy[t][i]+=a0*gy.x;
                fz[t][i]+=a3*gz.w; fz[t][i]+=a2*gz.z; fz[t][i]+=a1*gz.y; fz[t][i]+=a0*gz.x;
            }
        }
    }
    #pragma unroll
    for(int t=0;t<ntargets;++t) if(t<count) {
        #pragma unroll
        for(int i=0;i<nn;++i) {
            int j=lane+i*tile_nodes;
            if(j>=rows) continue;
            T *out=dot+3*(t*rows+j);
            out[0]=fx[t][i]; out[1]=fy[t][i]; out[2]=fz[t][i];
        }
    }
}

template<int rows,class T>
__device__ __forceinline__ void project_base(const T *b,const Quad<T> *h,T *field,T *linear,int lane)
{
    constexpr int per_lane=(rows+lanes-1)/lanes;
    T fx[per_lane]={},fy[per_lane]={},fz[per_lane]={};
    if(lane<4) linear[lane]=b[lane];
    project<rows,width>(b,h,lane,fx,fy,fz);
    #pragma unroll
    for(int i=0;i<per_lane;++i) {
        const int j=lane+i*lanes;
        if(j>=rows) continue;
        field[3*j]=fx[i];
        field[3*j+1]=fy[i];
        field[3*j+2]=fz[i];
    }
}

template<Field field,class T,class G>
__device__ __forceinline__ void target_modes(const G *tx,const Pair<T> *rec,int lane,int set,T *h)
{
    if constexpr(field==Field::dlpn) {
        if(set) {
            displacement<false,true>(tx,rec,lane,h);
            return;
        }
    }
    modes_at<field==Field::primary>(tx,rec,lane,h);
}

// Two passes per DLPn patch, both using the same shared H and B tiles.
// In FP32 a lane reuses one node's gradient across four targets. In FP64
// a half warp handles a single target to limit the register footprint.
template<int rows,class T>
struct GradientTile {
    static constexpr bool single=std::is_same_v<T,float>;
    static constexpr int batch=single ? 8:5;
    static constexpr int warps=single ? (rows==48 ? 8:9):5;
    static constexpr int nodes=single ? (rows+15)/16*16:16;
    static constexpr int targets=single ? 4:1;
};

// Keep translation work assignment, launch bounds and the launch in sync.
template<int rows,bool dlpn,class T,int batch> constexpr int eval_warps =
    dlpn ? GradientTile<rows,T>::warps:tile_warps<T,batch>;

template<int rows,Field field,bool combine=false,bool joint=false,class T,class G,int batch,int nh,int nb>
__device__ __forceinline__ void project_targets(const Group *ranges, const T *w, const Quad<T> *harmonics,
    const Pair<T> *rec, size_t start, size_t end, const G *tx, const G *sx, const G *ds,
    G *g1, G *g3, G *gas, T (&H)[batch][nh], T (&B)[batch][nb], int set=0,const T *factors=nullptr,int stride=0,
    const int *slot=nullptr,const G *cubic=nullptr,size_t pitch=0)
{
    constexpr bool primary=field==Field::primary, slpn=field==Field::slpn;
    using D=GradientTile<rows,T>;
    static_assert(!joint || (combine && slpn));
    constexpr int warps=eval_warps<rows,field==Field::dlpn,T,batch>;
    constexpr int groups=((primary ? slp_grad : slpn ? slpn_fields : fields)+31)/32;
    static_assert(nh>=(primary ? 292 : width) && nb>=groups*32);
    const int lane=threadIdx.x%32, warp=threadIdx.x/32;
    const int team=threadIdx.x/lanes;
    // Prime the first tile. Duplicate a valid displacement for the tail.
    if(team<batch) {
        const size_t t=start+team;
        target_modes<field>(tx+3*(t<end ? t:start),rec,lane%lanes,set,H[team]);
    }
    // In a joint projection, keep one running weighted sum per row in
    // registers. Project each of the first three translations immediately.
    // The fourth pass projects the sum in the same order as combine alone.
    constexpr int rounds=(groups+warps-1)/warps;
    constexpr int passes=joint ? 4:1;
    T sums[joint ? rounds:1][batch];
    for(size_t step=0;start+step/passes*batch<end;++step) {
        const size_t j=start+step/passes*batch;
        const int part=step%passes;
        __syncthreads();
        // One warp computes 32 rows for all targets. Reverse alternate
        // rounds to balance longer low-degree dot products across warps.
        constexpr int unroll_rows=joint ? rounds:1;
        #pragma unroll unroll_rows
        for(int iter=0;iter<rounds;++iter) {
            const int group=iter*warps+(iter%2 ? warps-1-warp:warp);
            if(group>=groups) continue;
            const Group range=ranges[group];
            #pragma unroll 1
            for(int q=part;q<part+(combine && !joint ? 4:1);++q) {
                // Each lane owns a rectangle of the warp's 32 x batch
                // outputs. Reuse each displacement load across its rows.
                // Native FP32 uses 2 x 10 for DLP and 4 x 5 for GL24 SLP.
                // GL16 SLP is faster with one row per lane.
                constexpr bool tiled=std::is_same_v<T,float> && batch==scalar_tile<T>;
                constexpr int nrows=!tiled ? 1 : field==Field::dlp ? 2 : rows==72 ? 4:1;
                static_assert(32%nrows==0 && batch%nrows==0);
                constexpr int ncols=batch/nrows, subgroup=32/nrows;
                const int row=lane%subgroup, first=(lane/subgroup)*ncols;
                const Quad<T> *v=reinterpret_cast<const Quad<T>*>(w+q*stride+range.offset)+row;
                T acc[nrows][ncols]={};
                constexpr int unroll_weights=sizeof(G)==sizeof(float) ? 8:4;
                #pragma unroll unroll_weights
                for(int i=0;i<range.count;i+=4) {
                    Quad<T> f[nrows];
                    #pragma unroll
                    for(int r=0;r<nrows;++r) f[r]=v[32*(i/4)+r*subgroup];
                    #pragma unroll
                    for(int s=0;s<ncols;++s) {
                        const Quad<T> d=*reinterpret_cast<const Quad<T>*>(H[first+s]+i);
                        #pragma unroll
                        for(int r=0;r<nrows;++r) {
                            acc[r][s]+=d.x*f[r].x;
                            acc[r][s]+=d.y*f[r].y;
                            acc[r][s]+=d.z*f[r].z;
                            acc[r][s]+=d.w*f[r].w;
                        }
                    }
                }
                #pragma unroll
                for(int r=0;r<nrows;++r) {
                    #pragma unroll
                    for(int s=0;s<ncols;++s) {
                        auto &dst=B[first+s][group*32+row+r*subgroup];
                        if constexpr(combine) {
                            static_assert(nrows==1);
                            const T scale=factors[4*(j+s<end ? j+s:j)+q];
                            if constexpr(joint) {
                                T &sum=sums[iter][s];
                                sum=(q ? sum:T(0))+scale*acc[r][s];
                                dst=q==3 ? sum:acc[r][s];
                            } else dst=(q ? dst:T(0))+scale*acc[r][s];
                        } else dst=acc[r][s];
                    }
                }
            }
        }
        __syncthreads();
        // Project B while spare teams produce H for the next tile.
        // All warps rejoin at the loop-head barrier. Only the weighted
        // pass uses the multiple-target projection below.
        if constexpr(field==Field::dlpn) {
            if(set) {
                constexpr int tile_nodes=D::nodes, ntargets=D::targets;
                constexpr int teams=batch/ntargets;
                static_assert(batch%ntargets==0 && teams*tile_nodes+batch*lanes<=warps*32);
                const int b=threadIdx.x/tile_nodes*ntargets;
                const size_t u=j+b;
                if(b<batch) {
                    if(u<end) project_gradient<rows,nb,tile_nodes,ntargets,T>(B+b,harmonics,tx+3*u,sx,ds,
                                          g3+3*u*rows,gas+16*u,threadIdx.x%tile_nodes,int(end-u),
                                          slot ? slot+3*u:nullptr,cubic);
                } else {
                    const int next=team-teams*tile_nodes/lanes;
                    if(next<batch && j+batch<end)
                        target_modes<field>(tx+3*(j+batch+next<end ? j+batch+next:j),rec,lane%lanes,set,H[next]);
                }
                continue;
            }
        }
        // In a wide block each projection lane owns three
        // nodes. A spare half-warp fills one GL16 or two GL24 targets.
        constexpr bool wide=combine ? batch==combine_tile<T> :
            (!slpn || std::is_same_v<T,double>) && field!=Field::dlpn && batch==scalar_tile<T>;
        constexpr int projection_lanes=wide ? rows/3:lanes;
        constexpr int writers=batch*projection_lanes;
        constexpr int next_teams=(warps*32-writers)/lanes;
        static_assert(next_teams>0 && writers%lanes==0);
        const int index=threadIdx.x/projection_lanes;
        const size_t t=j+index;
        if(index<batch) {
            if(t<end) {
                if constexpr(field==Field::dlpn)
                    project_base<rows,T>(B[index],harmonics,g1+3*t*rows,gas+16*t,lane%lanes);
                else if constexpr(slpn) {
                    const size_t out=t+part*pitch;
                    constexpr int unroll_nodes=wide && sizeof(T)==4 ? 4:2;
                    project0123<rows,projection_lanes,unroll_nodes>(B[index],harmonics,g1+4*out*rows,gas+4*out,
                                                        threadIdx.x%projection_lanes);
                } else
                    evaluate_field<rows,field,projection_lanes>(B[index],harmonics,
                        tx+t*3,sx,ds,g1+t*rows,g3+t*rows,gas+t,
                        threadIdx.x%projection_lanes,slot ? slot+3*t:nullptr,cubic);
            }
        } else if(j+batch<end && part==passes-1) {
            for(int u=team-writers/lanes;u<batch;u+=next_teams) {
                const size_t next=j+batch+u;
                target_modes<field>(tx+3*(next<end ? next:j),rec,lane%lanes,set,H[u]);
            }
        }
    }
}

template<int rows,bool slp,bool slpn,bool dlpn,int batch,class T,class G>
__device__ __forceinline__ void evaluate_patch(Layout table, Values<T> values, size_t patch,
    const int *__restrict__ offsets, const G *__restrict__ tx, const G *__restrict__ sx,
    const G *__restrict__ ds, const T *__restrict__ h, const T *__restrict__ a,
    Quad<T> *__restrict__ packed, T *__restrict__ work,
    G *__restrict__ g1, G *__restrict__ g3, G *__restrict__ gas,
    const int *slot,const G *cubic,
    EdgeTile<T,batch,slp,slpn>& tile)
{
    constexpr int cols=slp ? slp_width : width;
    auto &H=tile.H;
    auto &B=tile.B;
    const size_t start=offsets[patch], end=offsets[patch+1];
    if(start==end) return;
    const Pair<T> *rec=values.rec;
    T *w=work+size_t(blockIdx.x)*table.stride;
    Quad<T> *harmonics=packed+size_t(blockIdx.x)*rows*(cols/4)*(dlpn ? 4:1);
    if constexpr(prepare_in_block<T,batch>) {
        // The same block contracts the fit, packs its node harmonics,
        // and translates every target. The first loop barrier publishes both
        // arrays in this block's private slice of the reusable workspace.
        constexpr int count=inputs*(slp ? 2 : 1);
        const T *fit=a+patch*count;
        if constexpr(std::is_same_v<T,float> && batch==scalar_tile<T>) {
            // The sparse map repeatedly gathers from just one or two fits.
            // Finish reading them before B reuses the same shared storage.
            for(int i=threadIdx.x;i<count;i+=blockDim.x) tile.fit[i]=fit[i];
            __syncthreads();
            #pragma unroll 1
            for(int i=threadIdx.x;i<table.stride;i+=blockDim.x)
                w[i]=contract(table,values.weights,tile.fit,i);
            __syncthreads();
        } else {
            for(int i=threadIdx.x;i<table.stride;i+=blockDim.x)
                w[i]=contract(table,values.weights,fit,i);
        }
        for(int i=threadIdx.x;i<rows*cols/4;i+=blockDim.x)
            harmonics[i]=pack_node<rows>(h+patch*rows*cols,i);
    }
    if constexpr(dlpn) {
        for(int i=threadIdx.x;i<rows*cols/4;i+=blockDim.x)
            pack_gradient<rows>(h+patch*rows*cols,harmonics+rows*cols/4,i);
    }
    constexpr Field first_field=slp ? Field::primary : slpn ? Field::slpn : Field::dlp;
    const G *pos=slpn ? nullptr : sx+patch*rows*3;
    const G *tangent=slpn ? nullptr : ds+patch*rows*3;
    if constexpr(dlpn) {
        // Reuse DLP weights, packed harmonics and both shared tiles for
        // the field followed by a single weighted translation for its Jacobian.
        #pragma unroll 1
        for(int set=0;set<2;++set) {
            if(set) __syncthreads();
            project_targets<rows,Field::dlpn>(table.groups,w,harmonics,rec,start,end,
                                              tx,pos,tangent,g1,g3,gas,H,B,set,(const T*)nullptr,0,slot,cubic);
        }
    } else {
        project_targets<rows,first_field>(table.groups,w,harmonics,rec,start,end,tx,pos,tangent,g1,g3,gas,H,B,
                                           0,(const T*)nullptr,0,slot,cubic);
    }
    if constexpr(slp) {
        // Finish reading B and publish the tangent terms in g1 before
        // this block reuses H and B for the same patch's second field.
        __syncthreads();
        project_targets<rows,Field::gradient>(table.groups+slp_grad/32,w,harmonics,rec,start,end,
                                              tx,pos,tangent,g1,g3,gas,H,B);
    }
}

template<int rows,bool slp,bool slpn,bool dlpn,int batch,class T,class G>
__global__ __launch_bounds__((32*eval_warps<rows,dlpn,T,batch>))
void evaluate_fused(Layout table, Values<T> values, int first,int patches,
    const int *__restrict__ offsets, const G *__restrict__ tx, const G *__restrict__ sx,
    const G *__restrict__ ds, const T *__restrict__ h, const T *__restrict__ a,
    Quad<T> *__restrict__ packed, T *__restrict__ work,
    G *__restrict__ g1, G *__restrict__ g3, G *__restrict__ gas,
    const int *slot,const G *cubic)
{
    constexpr int warps=eval_warps<rows,dlpn,T,batch>;
    static_assert(warps*32 >= 2*batch*lanes);
    extern __shared__ __align__(16) char smem[];
    auto &tile=*reinterpret_cast<EdgeTile<T,batch,slp,slpn>*>(smem);
    // A block with a private scratch slice can process the next patch
    // after all readers finish. Prepacked inputs cover just one chunk.
    for(size_t p=first+blockIdx.x;p<patches;p+=gridDim.x) {
        evaluate_patch<rows,slp,slpn,dlpn>(table,values,p,offsets,tx,sx,ds,h,a,packed,
                                           work,g1,g3,gas,slot,cubic,tile);
        if constexpr(!prepare_in_block<T,batch> || dlpn) break;
        __syncthreads();
    }
}

template<class T, class V>
cudaError_t copy_table(T **ptr, const V &host)
{
    const size_t bytes=host.size()*sizeof(T);
    cudaError_t err=cudaMalloc(ptr,bytes);
    if(err==cudaSuccess) err=cudaMemcpy(*ptr,host.data(),bytes,cudaMemcpyHostToDevice);
    return err;
}
} // namespace qa16_fused

struct qa16_cuda_fused_plan {
    qa16_cuda_edge_plan *edge=nullptr;
    qa16_fused::Layout table{};
    qa16_fused::Values<float> single{};
    qa16_fused::Values<double> full{};
    bool slp=false, slpn=false;
    int sms=0,shared_limit=0;
    const int *slot=nullptr;
    const void *cubic=nullptr;
    void *workspace=nullptr;
    size_t workspace_bytes=0;
};

extern "C" cudaError_t qa16_cuda_fused_bind_cubic(qa16_cuda_fused_plan *plan,
    const int *slot,const void *weights)
{
    if(!plan || plan->slpn || bool(slot)!=bool(weights)) return cudaErrorInvalidValue;
    plan->slot=slot;
    plan->cubic=weights;
    return cudaSuccess;
}

extern "C" cudaError_t qa16_cuda_fused_destroy(qa16_cuda_fused_plan *plan)
{
    if(!plan) return cudaSuccess;
    cudaError_t err=qa16_cuda_edge_destroy(plan->edge);
    auto release=[&](void *p) {
        if(p) {
            cudaError_t status=cudaFree(p);
            if(err==cudaSuccess) err=status;
        }
    };
    release(plan->table.groups);
    release(plan->single.rec);
    release(plan->full.rec);
    release(plan->table.offsets);
    release(plan->single.weights);
    release(plan->full.weights);
    release(plan->workspace);
    delete plan;
    return err;
}

static cudaError_t create_fused(qa16_cuda_fused_plan **out, int patches, int order,
                                const int *counts, int pairs, const int *offsets, bool slp=false, bool slpn=false)
{
    using namespace qa16_fused;
    if(!out) return cudaErrorInvalidValue;
    *out=nullptr;
    auto plan=new (std::nothrow) qa16_cuda_fused_plan;
    if(!plan) return cudaErrorMemoryAllocation;
    plan->slp=slp;
    plan->slpn=slpn;
    int device=0;
    cudaError_t err=cudaGetDevice(&device);
    if(err==cudaSuccess)
        err=cudaDeviceGetAttribute(&plan->sms,cudaDevAttrMultiProcessorCount,device);
    if(err==cudaSuccess)
        err=cudaDeviceGetAttribute(&plan->shared_limit,cudaDevAttrMaxSharedMemoryPerBlockOptin,device);
    if(err!=cudaSuccess) { delete plan; return err; }
    if(offsets) {
        // The fused kernel only reads the offsets. Its transform is separate.
        plan->edge=new (std::nothrow) qa16_cuda_edge_plan{patches,order,pairs,offsets};
        if(!plan->edge) err=cudaErrorMemoryAllocation;
    } else {
        err=qa16_cuda_edge_create(&plan->edge,patches,order,counts);
    }
    if(err==cudaSuccess && plan->edge->pairs) {
        try {
            const Map host=make_map(slp,slpn);
            auto &t=plan->table;
            t.stride=host.stride();
            err=copy_table(&t.groups,host.groups);
            if(err==cudaSuccess) err=copy_table(&plan->full.rec,host.recurrence);
            if(err==cudaSuccess) err=copy_table(&t.offsets,host.offsets);
            if(err==cudaSuccess) err=copy_table(&plan->full.weights,host.weights);
            std::array<float2,153> rec;
            for(size_t i=0;i<rec.size();++i)
                rec[i]=make_float2(float(host.recurrence[i].x),float(host.recurrence[i].y));
            std::vector<Weight<float>> weights;
            weights.reserve(host.weights.size());
            for(auto w:host.weights) weights.push_back({w.input,float(w.scale)});
            if(err==cudaSuccess) err=copy_table(&plan->single.rec,rec);
            if(err==cudaSuccess) err=copy_table(&plan->single.weights,weights);
            if(err==cudaSuccess) {
                const size_t stride=t.stride+3*order*(slp ? slp_width : width);
                const size_t single=sizeof(float)*std::min(chunk_size<float>(order),patches);
                const size_t full=sizeof(double)*std::min(chunk_size<double>(order),patches);
                plan->workspace_bytes=stride*std::max(single,full);
                // Even a single-patch DLP plan can be reused for DLPn.
                if(!slp && !slpn)
                    plan->workspace_bytes=std::max(plan->workspace_bytes,sizeof(double)*(t.stride+12*order*width));
                if(slpn)
                    plan->workspace_bytes=std::max(plan->workspace_bytes,sizeof(double)*(4*t.stride+3*order*width));
                err=cudaMalloc(&plan->workspace,plan->workspace_bytes);
            }
            if(err==cudaSuccess) err=cudaStreamSynchronize(nullptr);
        } catch(const std::bad_alloc &) {
            err=cudaErrorMemoryAllocation;
        }
    }
    if(err!=cudaSuccess) {
        qa16_cuda_fused_destroy(plan);
        return err;
    }
    *out=plan;
    return cudaSuccess;
}

extern "C" cudaError_t qa16_cuda_fused_create(qa16_cuda_fused_plan **out,
                                               int patches, int order, const int *counts)
{
    return create_fused(out,patches,order,counts,0,nullptr);
}

extern "C" cudaError_t qa16_cuda_fused_create_device(qa16_cuda_fused_plan **out,
    int patches, int order, int pairs, const int *offsets)
{
    if(!out) return cudaErrorInvalidValue;
    *out=nullptr;
    if(patches<=0 || !supported(order) || pairs<=0 || !offsets) return cudaErrorInvalidValue;
    return create_fused(out,patches,order,nullptr,pairs,offsets);
}

namespace qa16_fused {
template<int rows,bool slp,bool slpn,bool dlpn,int batch,class T,class G>
cudaError_t launch_tiles(qa16_cuda_fused_plan *plan, const G *tx, const G *sx, const G *ds,
    const T *h, const T *a, G *g1, G *g3, G *gas, cudaStream_t stream)
{
    constexpr int threads=256;
    constexpr int cols=slp ? slp_width : width;
    constexpr int vectors=rows*cols/4;
    constexpr int pack_threads=slp ? 96 : threads;
    static_assert(vectors%pack_threads==0, "pack_nodes requires full blocks");
    const auto edge=plan->edge;
    constexpr int bytes=sizeof(EdgeTile<T,batch,slp,slpn>);
    if constexpr(bytes>48*1024) {
        auto err=cudaFuncSetAttribute(evaluate_fused<rows,slp,slpn,dlpn,batch,T,G>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
        if(err!=cudaSuccess) return err;
    }
    constexpr bool reuse=prepare_in_block<T,batch> && !dlpn;
    int chunk=chunk_size<T>(edge->order);
    if constexpr(reuse) chunk=std::min(chunk,plan->sms);
    if constexpr(dlpn) {
        chunk=std::min(chunk,int(plan->workspace_bytes/(sizeof(T)*(plan->table.stride+4*rows*cols))));
        // Fit all four packed tables within the scalar scratch budget.
        // On the tuning GPU, 116 patches fill two waves of 58 SMs.
        if(chunk>=116) chunk=chunk/116*116;
    }
    T *work=static_cast<T*>(plan->workspace);
    Values<T> values;
    if constexpr(std::is_same_v<T,double>) values=plan->full;
    else values=plan->single;
    for(int first=0;first<edge->patches;) {
        const int count=std::min(chunk,edge->patches-first);
        auto packed=reinterpret_cast<Quad<T>*>(work+size_t(count)*plan->table.stride);
        if constexpr(!prepare_in_block<T,batch>) {
            const dim3 grid((plan->table.stride+threads-1)/threads,count);
            prepare<slp><<<grid,threads,0,stream>>>(plan->table,values.weights,a+size_t(first)*inputs*(slp ? 2 : 1),work,edge->offsets+first);
            auto err=cudaGetLastError();
            if(err!=cudaSuccess) return err;
            pack_nodes<rows,cols,dlpn><<<count*(vectors/pack_threads),pack_threads,0,stream>>>(
                h+size_t(first)*rows*cols,packed,edge->offsets+first);
            err=cudaGetLastError();
            if(err!=cudaSuccess) return err;
        }
        constexpr int warps=eval_warps<rows,dlpn,T,batch>;
        evaluate_fused<rows,slp,slpn,dlpn,batch><<<count,warps*32,bytes,stream>>>(
            plan->table,values,first,edge->patches,edge->offsets,tx,sx,ds,h,a,packed,work,g1,g3,gas,
            plan->slot,static_cast<const G*>(plan->cubic));
        auto err=cudaGetLastError();
        if(err!=cudaSuccess) return err;
        if constexpr(reuse) break;
        first+=count;
    }
    return cudaSuccess;
}

template<int rows,bool slp,bool slpn,bool dlpn,class T,class G>
cudaError_t launch_order(qa16_cuda_fused_plan *plan, const G *tx, const G *sx, const G *ds,
    const T *h, const T *a, G *g1, G *g3, G *gas, cudaStream_t stream)
{
    // FP32 widens only the native scalar DLP and SLP. The mixed and
    // standalone gradient calls retain their original FP32 schedules.
    if constexpr(!dlpn && (std::is_same_v<T,double> || (!slpn && std::is_same_v<T,G>))) {
        constexpr int batch=scalar_tile<T>;
        if(plan->shared_limit>=int(sizeof(EdgeTile<T,batch,slp,slpn>)))
            return launch_tiles<rows,slp,slpn,dlpn,batch>(plan,tx,sx,ds,h,a,g1,g3,gas,stream);
    }
    constexpr int batch=dlpn ? GradientTile<rows,T>::batch:tile<T,slpn>;
    return launch_tiles<rows,slp,slpn,dlpn,batch>(plan,tx,sx,ds,h,a,g1,g3,gas,stream);
}

template<bool slp=false,bool slpn=false,bool dlpn=false,class T, class G>
cudaError_t launch_fused(qa16_cuda_fused_plan *plan, const G *tx, const G *sx, const G *ds,
    const T *h, const T *a, G *g1, G *g3, G *gas, cudaStream_t stream)
{
    if(!plan || plan->slp!=slp || plan->slpn!=slpn) return cudaErrorInvalidValue;
    const auto edge=plan->edge;
    if(!edge->pairs) return cudaSuccess;
    if(!tx || !h || !a || !g1 || !gas || (!slpn && (!sx || !ds || !g3))) return cudaErrorInvalidValue;
    if(edge->order==16) return launch_order<48,slp,slpn,dlpn>(plan,tx,sx,ds,h,a,g1,g3,gas,stream);
    return launch_order<72,slp,slpn,dlpn>(plan,tx,sx,ds,h,a,g1,g3,gas,stream);
}

// Four fits are separated by an entire batch of source patches. Each
// block owns one patch at a time and reuses its private workspace after
// the last projection, including when a window skips whole patch ranges.
template<int rows,int batch,bool joint,class T>
__global__ void __launch_bounds__((tile_warps<T,batch>*32)) combined_edges(
        Layout table,Values<T> v,int patches,const int *offsets,const T *tx,
        const T *h,const T *a,const T *factors,T *work,Quad<T> *packed,
        T *field,T *linear)
{
    extern __shared__ __align__(16) char smem[];
    auto &tile=*reinterpret_cast<EdgeTile<T,batch,false,true>*>(smem);
    const size_t pitch=joint ? offsets[patches]:0;
    T *w=work+4ull*blockIdx.x*table.stride;
    auto nodes=packed+blockIdx.x*rows*(width/4);
    for(size_t p=blockIdx.x;p<patches;p+=gridDim.x) {
        if(offsets[p]==offsets[p+1]) continue;
        for(int k=threadIdx.x;k<4*table.stride;k+=blockDim.x) {
            const size_t fit=size_t(k/table.stride)*patches+p;
            w[k]=contract(table,v.weights,a+fit*inputs,k%table.stride);
        }
        for(int k=threadIdx.x;k<rows*width/4;k+=blockDim.x)
            nodes[k]=pack_node<rows>(h+p*rows*width,k);
        // The first barrier in project_targets publishes w and nodes.
        project_targets<rows,Field::slpn,true,joint>(table.groups,w,nodes,v.rec,
            offsets[p],offsets[p+1],tx,(const T*)nullptr,(const T*)nullptr,
            field,(T*)nullptr,linear,tile.H,tile.B,0,factors,table.stride,nullptr,(const T*)nullptr,pitch);
        __syncthreads();
    }
}

template<int rows,bool joint,int batch,class T>
cudaError_t combine_launch(qa16_cuda_fused_plan *plan,const T *tx,const T *h,const T *a,
                          const T *factors,T *field,T *linear,cudaStream_t stream)
{
    const auto &t=plan->table;
    const auto &edge=*plan->edge;
    Values<T> v;
    if constexpr(std::is_same_v<T,float>) v=plan->single;
    else v=plan->full;
    constexpr int bytes=sizeof(EdgeTile<T,batch,false,true>);
    if constexpr(bytes>48*1024) {
        auto err=cudaFuncSetAttribute(combined_edges<rows,batch,joint,T>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
        if(err!=cudaSuccess) return err;
    }
    const int capacity=int(plan->workspace_bytes/(sizeof(T)*(4*t.stride+rows*width)));
    constexpr int blocks_per_sm=sizeof(T)==4 && batch!=combine_tile<T> ? 2:1;
    const int blocks=std::min({capacity,edge.patches,plan->sms*blocks_per_sm});
    if(!blocks) return cudaErrorInvalidValue;
    T *work=static_cast<T*>(plan->workspace);
    auto nodes=reinterpret_cast<Quad<T>*>(work+4ull*blocks*t.stride);
    combined_edges<rows,batch,joint><<<blocks,(tile_warps<T,batch>*32),bytes,stream>>>(
        t,v,edge.patches,edge.offsets,tx,h,a,factors,work,nodes,field,linear);
    return cudaGetLastError();
}

template<bool joint,class T>
cudaError_t combine(qa16_cuda_fused_plan *plan,const T *tx,const T *h,const T *a,
                    const T *factors,T *field,T *linear,cudaStream_t stream)
{
    if(!plan || !plan->slpn) return cudaErrorInvalidValue;
    if(!plan->edge->pairs) return cudaSuccess;
    if(!tx || !h || !a || !factors || !field || !linear) return cudaErrorInvalidValue;
    const bool gl16=plan->edge->order==16;
    constexpr int batch=combine_tile<T>;
    if(plan->shared_limit>=int(sizeof(EdgeTile<T,batch,false,true>))) {
        if(gl16) return combine_launch<48,joint,batch>(plan,tx,h,a,factors,field,linear,stream);
        return combine_launch<72,joint,batch>(plan,tx,h,a,factors,field,linear,stream);
    }
    if(gl16) return combine_launch<48,joint,tile<T,true>>(plan,tx,h,a,factors,field,linear,stream);
    return combine_launch<72,joint,tile<T,true>>(plan,tx,h,a,factors,field,linear,stream);
}
} // namespace qa16_fused

extern "C" cudaError_t qa16_cuda_lap3ddlp_fused_r64(qa16_cuda_fused_plan *plan,
    const double *tx, const double *sx, const double *ds, const double *h,
    const double *a, double *g1, double *g3, double *gas, cudaStream_t stream)
{
    return qa16_fused::launch_fused(plan,tx,sx,ds,h,a,g1,g3,gas,stream);
}

extern "C" cudaError_t qa16_cuda_lap3ddlp_fused_r32(qa16_cuda_fused_plan *plan,
    const float *tx, const float *sx, const float *ds, const float *h,
    const float *a, float *g1, float *g3, float *gas, cudaStream_t stream)
{
    return qa16_fused::launch_fused(plan,tx,sx,ds,h,a,g1,g3,gas,stream);
}

extern "C" cudaError_t qa16_cuda_lap3ddlp_fused_mixed(qa16_cuda_fused_plan *plan,
    const double *tx, const double *sx, const double *ds, const float *h,
    const float *a, double *g1, double *g3, double *gas, cudaStream_t stream)
{
    return qa16_fused::launch_fused(plan,tx,sx,ds,h,a,g1,g3,gas,stream);
}

extern "C" cudaError_t qa16_cuda_slp_fused_create_device(qa16_cuda_fused_plan **out,
    int patches, int order, int pairs, const int *offsets)
{
    if(!out) return cudaErrorInvalidValue;
    *out=nullptr;
    if(patches<=0 || !supported(order) || pairs<=0 || !offsets) return cudaErrorInvalidValue;
    return create_fused(out,patches,order,nullptr,pairs,offsets,true);
}

extern "C" cudaError_t qa16_cuda_lap3dslp_fused_r64(qa16_cuda_fused_plan *plan,
    const double *tx, const double *sx, const double *ds, const double *h,
    const double *a, double *g1, double *g3, double *gas, cudaStream_t stream)
{
    return qa16_fused::launch_fused<true>(plan,tx,sx,ds,h,a,g1,g3,gas,stream);
}

extern "C" cudaError_t qa16_cuda_lap3dslp_fused_r32(qa16_cuda_fused_plan *plan,
    const float *tx, const float *sx, const float *ds, const float *h,
    const float *a, float *g1, float *g3, float *gas, cudaStream_t stream)
{
    return qa16_fused::launch_fused<true>(plan,tx,sx,ds,h,a,g1,g3,gas,stream);
}

extern "C" cudaError_t qa16_cuda_slpn_fused_create_device(qa16_cuda_fused_plan **out,
    int patches, int order, int pairs, const int *offsets)
{
    if(!out) return cudaErrorInvalidValue;
    *out=nullptr;
    if(patches<=0 || !supported(order) || pairs<=0 || !offsets) return cudaErrorInvalidValue;
    return create_fused(out,patches,order,nullptr,pairs,offsets,false,true);
}

extern "C" cudaError_t qa16_cuda_lap3dslpn_fused_r64(qa16_cuda_fused_plan *plan,
    const double *tx, const double *harmonics, const double *a,
    double *fields, double *linear, cudaStream_t stream)
{
    return qa16_fused::launch_fused<false,true,false,double,double>(plan,tx,nullptr,nullptr,
        harmonics,a,fields,nullptr,linear,stream);
}

extern "C" cudaError_t qa16_cuda_lap3dslpn_fused_r32(qa16_cuda_fused_plan *plan,
    const float *tx, const float *harmonics, const float *a,
    float *fields, float *linear, cudaStream_t stream)
{
    return qa16_fused::launch_fused<false,true,false,float,float>(plan,tx,nullptr,nullptr,
        harmonics,a,fields,nullptr,linear,stream);
}

extern "C" cudaError_t qa16_cuda_lap3ddlpn_fused_r64(qa16_cuda_fused_plan *plan,
    const double *tx, const double *sx, const double *ds, const double *h,
    const double *a, double *field, double *dot, double *linear, cudaStream_t stream)
{
    return qa16_fused::launch_fused<false,false,true>(plan,tx,sx,ds,h,a,field,dot,linear,stream);
}

extern "C" cudaError_t qa16_cuda_lap3ddlpn_fused_r32(qa16_cuda_fused_plan *plan,
    const float *tx, const float *sx, const float *ds, const float *h,
    const float *a, float *field, float *dot, float *linear, cudaStream_t stream)
{
    return qa16_fused::launch_fused<false,false,true>(plan,tx,sx,ds,h,a,field,dot,linear,stream);
}

extern "C" cudaError_t qa16_cuda_combine_fused_r64(qa16_cuda_fused_plan *plan,const double *tx,
    const double *h,const double *a,const double *factors,double *field,double *linear,cudaStream_t stream) {
    return qa16_fused::combine<false>(plan,tx,h,a,factors,field,linear,stream);
}
extern "C" cudaError_t qa16_cuda_combine_fused_r32(qa16_cuda_fused_plan *plan,const float *tx,
    const float *h,const float *a,const float *factors,float *field,float *linear,cudaStream_t stream) {
    return qa16_fused::combine<false>(plan,tx,h,a,factors,field,linear,stream);
}
extern "C" cudaError_t qa16_cuda_combine_components_r64(qa16_cuda_fused_plan *plan,const double *tx,
    const double *h,const double *a,const double *factors,double *field,double *linear,cudaStream_t stream) {
    return qa16_fused::combine<true>(plan,tx,h,a,factors,field,linear,stream);
}
extern "C" cudaError_t qa16_cuda_combine_components_r32(qa16_cuda_fused_plan *plan,const float *tx,
    const float *h,const float *a,const float *factors,float *field,float *linear,cudaStream_t stream) {
    return qa16_fused::combine<true>(plan,tx,h,a,factors,field,linear,stream);
}
