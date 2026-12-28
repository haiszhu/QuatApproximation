// The level-4 edges at order 16: the singularity swap takes the cubic remainder of the edge integrand out of the density, so that a
// patch's targets need it once. Also the pass over the status arrays. qa16_gpu_translate_edge_integrand_r64 and the plans of
// src/linux_cuda/rrq16_plan.cpp call both. Build with --fmad=false.
#include "swaps_vr16.hpp"
#include <thrust/complex.h>

namespace qa16 {
namespace {
constexpr unsigned threads = 128;

__global__ void status_kernel(unsigned count, const int *info, const int *levels, int *summary, int *slots)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    if (slots) {
        slots[i]=levels[i]==4 ? atomicAdd(summary+1,1) : -1;
        if(info[i]!=0) atomicMax(summary,int(i+1));
    } else if (levels) {
        const int steps = info[i], level = levels[i];
        if (steps == 0 && level == 3)
            atomicAdd(summary + 1, 1);
        else if (steps < 1 || steps > 40 || level < 0 || level > 4)
            atomicMax(summary, int(i+1));
    } else if (info[i] != 0) {
        atomicMax(summary, int(i+1));
    }
}

// Theorem, geometry weights T, U, J and D. All complex arithmetic is
// independent of density. Store only nonreal level-4 projections and leave
// the ordinary line weights intact. One block owns the three patch edges.
// A Stokes plan also keeps root(16,slots): the root z, r(z), dy(z) and
// Im(z)^-1 K3 H(z)^-3/2, with which rrq16_stokes.cu takes its extra edge term.
// The DLP traction (dn) needs K5 there too and keeps root(32,slots), with r',
// (r x dy)' and the two factors of its fifth power. A real root keeps its
// direct w3 in that space, and its slot becomes -2-slot.
template<class T,int n,bool fifth,bool dn>
__global__ void project_swaps(const int *offsets,int *slot,const T *roots,
    const T *gl,const T *wgl,const T *moments,const T *edge,const T *ds,
    const T *tx,const T *frame,const T *w1,T *w3,T *cubic,T *jac,int *status,T *root)
{
    using C=thrust::complex<T>;
    constexpr bool slopes=fifth || dn;
    constexpr int root_size=dn ? 32:16;
    const size_t p=blockIdx.x;
    __shared__ T lambda[n];
    const unsigned i=threadIdx.x;
    if(i<n) lambda[i]=(i%2 ? T(1) : T(-1))*sqrt((T(1)-gl[i]*gl[i])*wgl[i]);
    __syncthreads();
    for(size_t q=3ull*offsets[p]+i;q<3ull*offsets[p+1];q+=blockDim.x) {
        const int id=slot[q];
        if(id<0) continue;
        const T beta=roots[2*q+1];
        const T a=roots[2*q];
        if(beta==0) {
            slot[q]=-1;
            if constexpr(dn) {
                slot[q]=-2-id;
                for(int k=0;k<n;++k) root[size_t(id)*root_size+k]=w3[q*n+k];
            }
            // r vanishes at a real root beyond the ends, so the two factors
            // of r in the Stokes numerators leave 1/R.
            if(root && fabs(a)>1)
                for(int k=0;k<n;++k) w3[q*n+k]=w1[q*n+k];
            continue;
        }
        // Exact boundary samples are packed in levels of n, 4n, 8n, 16n.
        const size_t first=3*29*n*(3*p+q%3);
        const T *y=edge+first, *d=ds+first, *x=tx+3*(q/3);
        T *tw=cubic+size_t(id)*3*n;
        T *df=fifth ? jac+size_t(id)*(9*n+12) : nullptr;
        const T *raw=moments+(slopes ? 4:2)*q;
        const C k3(raw[0],raw[1]);
        C sum{},rz[3]{},dz[3]{},H{},slope{},d_anchor{};
        int anchor=0;
        T largest=0;
        // Interpolate r, d and H=R^2/q separately. Derivatives use the
        // barycentric interpolant of the same relative nodal coordinates.
        #pragma unroll 1
        for(int k=0;k<n;++k) {
            const C iz=T(1)/C(a-gl[k],beta), v=lambda[k]*iz;
            sum+=v;
            if constexpr(slopes) {
                slope+=v*iz;
                if(thrust::norm(v)>largest) { largest=thrust::norm(v); anchor=k; }
            }
            T rr=0;
            #pragma unroll
            for(int c=0;c<3;++c) {
                const T r=y[3*k+c]-x[c];
                rz[c]+=v*r;
                dz[c]+=v*d[3*k+c];
                rr+=r*r;
            }
            H+=v*(rr*thrust::norm(iz));
        }
        const C scale=T(1)/sum;
        H*=scale;
        T aa=0,ab=0,bb=0;
        #pragma unroll
        for(int c=0;c<3;++c) {
            rz[c]*=scale;
            dz[c]*=scale;
            ab+=rz[c].real()*rz[c].imag();
            bb+=rz[c].imag()*rz[c].imag();
        }
        // At a simple root r.r=0 (bilinear dot). Restore orthogonality
        // and equal norms before multiplying the small factors of r.
        if(!(bb>0 && H.real()>0)) { status[q]=4; continue; }
        #pragma unroll
        for(int c=0;c<3;++c) {
            rz[c].real(rz[c].real()-rz[c].imag()*(ab/bb));
            aa+=rz[c].real()*rz[c].real();
        }
        if(!(aa>0)) { status[q]=4; continue; }
        C rd{};
        #pragma unroll
        for(int c=0;c<3;++c) {
            rz[c].real(rz[c].real()*sqrt(bb/aa));
            rd+=rz[c]*dz[c];
        }
        const C c3=k3/(H*thrust::sqrt(H));
        if(root) {
            T *v=root+root_size*size_t(id);
            v[0]=a; v[1]=beta;
            #pragma unroll
            for(int c=0;c<3;++c) {
                v[2+2*c]=rz[c].real(); v[3+2*c]=rz[c].imag();
                v[8+2*c]=dz[c].real(); v[9+2*c]=dz[c].imag();
            }
            v[14]=c3.real()/beta; v[15]=c3.imag()/beta;
        }
        C P[3][3],Q[3][3],rp[3]{},dp[3]{},hp{};
        if constexpr(slopes) {
            slope*=scale;
            T rr0=0;
            #pragma unroll
            for(int c=0;c<3;++c) {
                const T r=y[3*anchor+c]-x[c];
                rr0+=r*r;
            }
            const T h0=rr0/thrust::norm(C(a-gl[anchor],beta));
            #pragma unroll 1
            for(int k=0;k<n;++k) {
                if(k==anchor) continue;
                const C iz=T(1)/C(a-gl[k],beta);
                const C de=lambda[k]*iz*scale*(slope-iz);
                // Sum ell'_k = 0. Avoid subtracting the two largest
                // reciprocal terms when z is next to a GL node.
                d_anchor-=de;
                T rr=0;
                #pragma unroll
                for(int c=0;c<3;++c) {
                    const T r=y[3*k+c]-x[c];
                    rr+=r*r;
                    rp[c]+=de*(r-(y[3*anchor+c]-x[c]));
                    dp[c]+=de*(d[3*k+c]-d[3*anchor+c]);
                }
                hp+=de*(rr*thrust::norm(iz)-h0);
            }
        }
        if constexpr(dn) {
            // -6 (r.a)(f.(r x dy)) r / R^5. Its factor at the root, and that of
            // the derivative of the numerator, whose H part is in the first.
            const C eta=k3/C(0,2*beta), k5(raw[2],raw[3]);
            const C f5=T(-6)/(beta*H*H*thrust::sqrt(H));
            const C value=f5*(k5-eta.imag()/beta-T(2.5)*eta*hp/H), change=f5*eta;
            T *v=root+root_size*size_t(id)+16;
            #pragma unroll
            for(int c=0;c<3;++c) {
                const int u=(c+1)%3,w=(c+2)%3;
                const C dh=rp[u]*dz[w]-rp[w]*dz[u]+rz[u]*dp[w]-rz[w]*dp[u];
                v[2*c]=rp[c].real(); v[1+2*c]=rp[c].imag();
                v[6+2*c]=dh.real(); v[7+2*c]=dh.imag();
            }
            v[12]=value.real(); v[13]=value.imag();
            v[14]=change.real(); v[15]=change.imag();
        }
        if constexpr(fifth) {
            const C eta=k3/C(0,2*beta), k5(raw[2],raw[3]);
            const C f5=T(3)/(H*H*thrust::sqrt(H));
            C h[3],dh[3],b[3],db[3];
            #pragma unroll
            for(int c=0;c<3;++c) {
                const int u=(c+1)%3,v=(c+2)%3;
                h[c]=rz[u]*dz[v]-rz[v]*dz[u];
                dh[c]=rp[u]*dz[v]-rp[v]*dz[u]+rz[u]*dp[v]-rz[v]*dp[u];
                df[9*n+9+c]=(c3*h[c]).imag()/beta;
            }
            #pragma unroll
            for(int c=0;c<3;++c) {
                const int u=(c+1)%3,v=(c+2)%3;
                b[c]=rz[u]*h[v]-rz[v]*h[u];
                db[c]=rp[u]*h[v]-rp[v]*h[u]+rz[u]*dh[v]-rz[v]*dh[u]-T(2.5)*b[c]*hp/H;
            }
            #pragma unroll
            for(int c=0;c<3;++c) {
                #pragma unroll
                for(int v=0;v<3;++v) {
                    df[9*n+3*c+v]=(c3*rz[c]*dz[v]).imag()/beta;
                    const C B=T(2)*rz[c]*dz[v]-dz[c]*rz[v]-(c==v ? rd:C{});
                    P[c][v]=c3*B+f5*((k5-eta.imag()/beta)*rz[c]*b[v]+eta*(rp[c]*b[v]+rz[c]*db[v]));
                    Q[c][v]=eta*f5*rz[c]*b[v];
                }
            }
        }
        bool ok=true;
        #pragma unroll 1
        for(int k=0;k<n;++k) {
            const C iz=T(1)/C(a-gl[k],beta),ell=lambda[k]*iz*scale;
            T r[3],rr=0,rt=0;
            const auto t=d+3*k;
            #pragma unroll
            for(int c=0;c<3;++c) {
                r[c]=y[3*k+c]-x[c]; rr+=r[c]*r[c]; rt+=r[c]*t[c];
            }
            const T base=w1[q*n+k]/(rr*sqrt(rr));
            // Scalar projections emit T.F directly, hence unit multiplier.
            w3[q*n+k]=T(1);
            #pragma unroll
            for(int c=0;c<3;++c) {
                tw[3*k+c]=base*(rt*r[c]-rr*t[c])+(ell*c3*rd*rz[c]).imag()/beta;
                if constexpr(fifth) {
                    const int u=(c+1)%3,v=(c+2)%3;
                    df[9*n+9+c]+=base*(r[u]*t[v]-r[v]*t[u]);
                    const C de=k==anchor ? d_anchor : ell*(slope-iz);
                    #pragma unroll
                    for(int l=0;l<3;++l) {
                        df[9*n+3*c+l]+=base*r[c]*t[l];
                        const T B=2*r[c]*t[l]-t[c]*r[l]-(c==l ? rt:T(0));
                        const T val=base*(B+T(3)*r[c]*(rt*r[l]-rr*t[l])/rr)
                                +(ell*P[c][l]+de*Q[c][l]).imag()/beta;
                        df[9*k+3*c+l]=val;
                    }
                }
            }
        }
        // Use the common physical edge for both incident patches. Only
        // rotate the finished coefficients into the quaternion frame.
        // T <- O T, J <- O J / alpha, (D,U) <- O (D,U) O^T / alpha.
        const T *O=frame+13*p;
        #pragma unroll 1
        for(int k=0;k<n+int(fifth);++k) {
            T *v=k<n ? tw+3*k : df+9*n+9;
            const T t[3]={v[0],v[1],v[2]};
            #pragma unroll
            for(int i=0;i<3;++i) {
                v[i]=(O[i]*t[0]+O[i+3]*t[1]+O[i+6]*t[2])/(k<n ? T(1):O[12]);
                ok&=isfinite(v[i]);
            }
            if constexpr(fifth) {
                T *A=df+9*k;
                T tmp[3][3];
                #pragma unroll
                for(int i=0;i<3;++i)
                    #pragma unroll
                    for(int j=0;j<3;++j)
                        tmp[i][j]=O[i]*A[j]+O[i+3]*A[j+3]+O[i+6]*A[j+6];
                #pragma unroll
                for(int i=0;i<3;++i)
                    #pragma unroll
                    for(int j=0;j<3;++j) {
                        A[3*i+j]=(tmp[i][0]*O[j]+tmp[i][1]*O[j+3]+tmp[i][2]*O[j+6])/O[12];
                        ok&=isfinite(A[3*i+j]);
                    }
            }
        }
        if(!ok) status[q]=3;
    }
}
}

cudaError_t summarize(int count, const int *info, const int *levels, int *summary, int *slots)
{
    const unsigned blocks = (unsigned(count) + threads - 1) / threads;
    status_kernel<<<blocks,threads>>>(count,info,levels,summary,slots);
    return cudaGetLastError();
}

template<class T>
cudaError_t prepare_swaps(int patches,int order,const int *offsets,int *slot,const T *roots,
    const T *gl,const T *wgl,const T *moments,const T *edge,const T *ds,
    const T *tx,const T *frame,const T *w1,T *w3,T *cubic,T *jac,int *status,T *root,bool dn)
{
    if ((order!=16 && order!=24) || (dn && (jac || !root))) return cudaErrorInvalidValue;
    auto kernel=order==16 ? (jac ? project_swaps<T,16,true,false>:project_swaps<T,16,false,false>)
                          : (jac ? project_swaps<T,24,true,false>:project_swaps<T,24,false,false>);
    if(dn) kernel=order==16 ? project_swaps<T,16,false,true>:project_swaps<T,24,false,true>;
    kernel<<<patches,threads>>>(offsets,slot,roots,gl,wgl,moments,edge,ds,tx,frame,w1,w3,cubic,jac,status,root);
    return cudaGetLastError();
}
template cudaError_t prepare_swaps<double>(int,int,const int*,int*,const double*,const double*,const double*,
    const double*,const double*,const double*,const double*,const double*,const double*,double*,double*,double*,int*,double*,bool);
template cudaError_t prepare_swaps<float>(int,int,const int*,int*,const float*,const float*,const float*,
    const float*,const float*,const float*,const float*,const float*,const float*,float*,float*,float*,int*,float*,bool);
}
