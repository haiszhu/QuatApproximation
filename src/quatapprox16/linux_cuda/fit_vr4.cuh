// Order 4: the fits of a patch, for device code, in FP64. The CPU has them in orders/vr4.f90 and quatapprox.f90, which derive them: a
// quaternion fit for the Laplace DLP and SLPn, and harmonic polynomials of degree 4 for all other kernels.
#pragma once
#include "patchgeom16/linux_cuda/launch.cuh"

namespace qa4 {
using rf4::V3; using rf4::Complex; using rf4::load; using rf4::operator*;
using rrq4::Tables;
constexpr int nv=10,nb=25,ne=12;                       // nodes, harmonic polynomials, and nodes of the edges, four on each
// The edge nodes in the harmonic fits, 0 to 3 and 11, and the row of edge node i there, or -1
__device__ inline int fit_node(int row) { return row<4 ? row:11; }
__device__ inline int fit_row(int i) { return i<4 ? 2*nv+i:i==11 ? 2*nv+4:-1; }

// The harmonic polynomials: the even ones, x^i y^j made harmonic, have the numbers even(i,j), and the odd ones, z x^i y^j, odd(i,j).
__host__ __device__ constexpr int even(int i,int j) { return (i+j)*(i+j+1)/2+j; }
__host__ __device__ constexpr int odd(int i,int j) { return 15+even(i,j); }
// Their values at a. Without all, those alone that the slopes take.
template<bool all,class T> __device__ inline void harmonic_basis(V3<T> a,T *h)
{
    const T x=a.x,y=a.y,z=a.z,xx=x*x,yy=y*y,zz=z*z;
    h[0]=1; h[1]=x; h[2]=y; h[3]=xx-zz; h[4]=x*y; h[5]=yy-zz;
    h[6]=x*(xx-3*zz); h[7]=y*(xx-zz); h[8]=x*(yy-zz); h[9]=y*(yy-3*zz);
    h[15]=z; h[16]=z*x; h[17]=z*y; h[18]=z*(xx-zz/3); h[19]=z*x*y; h[20]=z*(yy-zz/3);
    if constexpr(all) {
        h[10]=xx*xx-6*xx*zz+zz*zz; h[11]=x*y*(xx-3*zz); h[12]=xx*yy-zz*(xx+yy)+zz*zz/3; h[13]=x*y*(yy-3*zz); h[14]=yy*yy-6*yy*zz+zz*zz;
        h[21]=z*x*(xx-zz); h[22]=z*y*(xx-zz/3); h[23]=z*x*(yy-zz/3); h[24]=z*y*(yy-zz);
    }
}
// Their derivatives along d, from the values h: f(number, derivative, degree)
template<class T,class F> __device__ inline void harmonic_slopes(const T *h,V3<T> d,F f)
{
#pragma unroll
    for(int k=0;k<=4;++k)
#pragma unroll
        for(int j=0;j<=k;++j) {
            const int i=k-j;
            T s=0,o=k<4 ? d.z*h[even(i,j)]:T(0);
            if(i>0) s+=d.x*T(i)*h[even(i-1,j)];
            if(j>0) s+=d.y*T(j)*h[even(i,j-1)];
            if(i>1) s-=d.z*T(i*(i-1))*h[odd(i-2,j)];
            if(j>1) s-=d.z*T(j*(j-1))*h[odd(i,j-2)];
            f(even(i,j),s,k);
            if(k==4) continue;
            if(i>0) o+=d.x*T(i)*h[odd(i-1,j)];
            if(j>0) o+=d.y*T(j)*h[odd(i,j-1)];
            f(odd(i,j),o,k+1);
        }
}

struct Quaternion { double re; V3<double> im; };
__device__ inline Quaternion operator*(Quaternion a,Quaternion b)
{
    return {a.re*b.re-dot(a.im,b.im),a.re*b.im+b.re*a.im+cross(a.im,b.im)};
}
__device__ inline Quaternion operator-(Quaternion a,Quaternion b) { return {a.re-b.re,a.im-b.im}; }
__device__ inline double norm2(Quaternion a) { return a.re*a.re+dot(a.im,a.im); }
__device__ inline double norm2(double a) { return a*a; }
__device__ inline Quaternion inverse(Quaternion a) { const double s=1/norm2(a); return {s*a.re,-s*a.im}; }
__device__ inline double inverse(double a) { return 1/a; }

// a(n,n+m) = [A, b] in shared memory to [., A^-1 b], by the threads of a block: elimination with row pivots. False if A is singular.
template<class Q> __device__ inline bool solve(int n,int m,Q *a)
{
    const int width=n+m,me=threadIdx.x,team=blockDim.x;
    bool regular=true;
    __syncthreads();
    for(int k=0;k<n;++k) {
        int best=k;
        for(int i=k+1;i<n;++i) if(norm2(a[i*width+k])>norm2(a[best*width+k])) best=i;
        regular=regular && norm2(a[best*width+k])>0;
        const Q over=inverse(a[best*width+k]);
        __syncthreads();
        for(int j=me;j<width;j+=team) {
            const Q v=over*a[best*width+j];
            a[best*width+j]=a[k*width+j];
            a[k*width+j]=v;
        }
        __syncthreads();
        const int rest=width-k-1;
        for(int q=me;q<n*rest;q+=team) {
            const int i=q/rest,j=k+1+q%rest;
            if(i!=k) a[i*width+j]=a[i*width+j]-a[i*width+k]*a[k*width+j];
        }
        __syncthreads();
    }
    return regular;
}

// ---- The quaternion fit. ----

// A symmetric matrix without trace times v, and E v of the third derivatives E: xxx, xxy, xxz, xyy, xyz, yyy and yyz
template<class T> struct Traceless { T xx,xy,xz,yy,yz; };
template<class T> __device__ inline V3<T> operator*(Traceless<T> a,V3<T> v)
{
    return {a.xx*v.x+a.xy*v.y+a.xz*v.z,a.xy*v.x+a.yy*v.y+a.yz*v.z,a.xz*v.x+a.yz*v.y-(a.xx+a.yy)*v.z};
}
template<class T> __device__ inline Traceless<T> contract(const T *e,V3<T> v)
{
    return {e[0]*v.x+e[1]*v.y+e[2]*v.z,e[1]*v.x+e[3]*v.y+e[4]*v.z,e[2]*v.x+e[4]*v.y-(e[0]+e[3])*v.z,e[3]*v.x+e[5]*v.y+e[6]*v.z,
            e[4]*v.x+e[6]*v.y-(e[1]+e[5])*v.z};
}
constexpr int quaternion_size=16+12*ne;                // l, S and E, then the twelve terms at the edge nodes

// The ten columns at a node, the gradients of Im(R_l^p) for l = 1 to 4 and p = 1 to l: md_poly of orders/vr4.f90
__device__ inline void columns(const double *s,V3<double> *g)
{
    const double x=s[0],y=s[1],z=s[2],xx=x*x,yy=y*y,zz=z*z;
    const auto set=[&](int j,double c,double a,double b,double d) { g[j]={c*a,c*b,c*d}; };
    set(0,-0.70710678118654752,0,0,1);
    set(1,-1.2247448713915890,z,0,x);
    set(2,1.2247448713915890,0,z,y);
    set(3,-0.43301270189221932,8*x*z,-2*y*z,4*xx-yy-3*zz);
    set(4,2.7386127875258306,y*z,x*z,x*y);
    set(5,-0.55901699437494742,0,6*y*z,3*(yy-zz));
    set(6,-0.55901699437494742,3*z*(4*xx-yy-zz),-6*x*y*z,x*(4*xx-3*yy-9*zz));
    set(7,0.79056941504209483,12*x*y*z,z*(6*xx-3*yy-zz),y*(6*xx-yy-3*zz));
    set(8,-1.4790199457749040,z*(3*yy-zz),6*x*y*z,3*x*(yy-zz));
    set(9,2.0916500663351889,0,z*(3*yy-zz),y*(yy-3*zz));
}

// A patch's fit, sum over k of g_k(x_i) a_k = q_i with ten quaternions a. g_0 is constant, so the row of node 0 taken from the others
// leaves nine unknowns. m(9,10) is shared.
template<class Q> __device__ inline bool quaternion_fit(const double (*x)[3],Q density,Quaternion *m,Quaternion *a)
{
    V3<double> first[nv],g[nv];
    columns(x[0],first);
    const Quaternion q0=density(0);
    for(int i=threadIdx.x;i<nv-1;i+=blockDim.x) {
        columns(x[i+1],g);
        for(int j=0;j<nv-1;++j) m[i*nv+j]={0,g[j+1]-first[j+1]};
        m[i*nv+nv-1]=density(i+1)-q0;
    }
    const bool regular=solve(nv-1,1,m);
    Quaternion rest=q0;
    for(int k=1;k<nv;++k) { a[k]=m[(k-1)*nv+nv-1]; rest=rest-Quaternion{0,first[k]}*a[k]; }
    a[0]=inverse(Quaternion{0,first[0]})*rest;
    return regular;
}

// What step 7 needs of a: h of H on fifteen polynomials, H(0), then l and its gradient at 0, S and E, see edge_patch_r64 of
// apple_arm64/edges_vr4.c
template<class T> __device__ inline void quaternion_fields(const Tables& t,const double (*node)[3],const double (*slope)[3],const Quaternion *a,
    double factor,T *fit)
{
    double c[64];
    for(int r=0;r<64;++r) {
        c[r]=0;
        for(int k=0;k<4;++k) {
            const int at=t.harmonic_index[r][k],part=at%4;
            const Quaternion& q=a[at/4];
            c[r]+=t.harmonic_value[r][k]*(part==0 ? q.re:part==1 ? q.im.x:part==2 ? q.im.y:q.im.z);
        }
        c[r]*=factor;
    }
    for(int k=0;k<16;++k) fit[k]=T(c[48+k]);
    const Traceless<double> second{c[52],c[53],c[54],c[55],c[56]};
    for(int i=0;i<ne;++i) {
        const V3<double> s=load<double>(node[i]),d=load<double>(slope[i]);
        const double x=s.x,y=s.y,z=s.z,xx=z*z-x*x,yy=z*z-y*y,dxx=z*d.z-x*d.x,dyy=z*d.z-y*d.y,dxy=x*d.y+y*d.x;
        // The slopes of x, y, z, x^2, xy, xz, y^2, yz, x^3, x^2y, x^2z, xy^2, xyz, y^3 and y^2z, made harmonic
        const double p[15]={d.x,d.y,d.z,dxx,dxy,x*d.z+z*d.x,dyy,y*d.z+z*d.y,xx*d.x+2*x*z*d.z,xx*d.y+2*y*dxx,2*x*z*d.x-xx*d.z,
                            yy*d.x+2*x*dyy,x*y*d.z+z*dxy,yy*d.y+2*y*z*d.z,2*y*z*d.y-yy*d.z};
        V3<double> h{0,0,0};
        for(int b=0;b<15;++b) h=h+p[b]*load<double>(c+3*b);
        const Traceless<double> n=contract(c+57,d);
        const V3<double> w=cross(second*d+n*s,s);
        const double zz=-(n.xx+n.yy);
        const double o[12]={dot(load<double>(c+45),d)+dot(s,h),w.x,w.y,w.z,n.xy*z-n.xz*y,n.yz*x-n.xy*z,(n.yy-n.xx)*z+n.xz*x-n.yz*y,
                            (n.xx-zz)*y+n.yz*z-n.xy*x,(zz-n.yy)*x+n.xy*y-n.xz*z,d.x,d.y,d.z};
        for(int k=0;k<12;++k) fit[16+12*i+k]=T(o[k]);
    }
}

// ---- The harmonic fits. A kernel is rows of terms: row o of term q is sum_b c(b) J_b, and for a gradient sum_i e(i) int l_i/R too,
// with J the integrals of the polynomials and l_i the cubics of the edge nodes. The Laplace kernels have one term, the Helmholtz ones one for
// the density 1 at each node, whose Laplace layers step 8 needs, and Stokes four, with the weights 1 and x or a.x and a. ----

__host__ __device__ constexpr bool quaternion(int k) { return k==1 || k==2; }
__host__ __device__ constexpr int terms(int k) { return lp8::helmholtz(k) ? nv:lp8::stokes(k) ? 4:1; }
__host__ __device__ constexpr int rows(int k) { return k==9 ? 4:lp8::outputs(k); }       // the Helmholtz DLPn needs the DLP too
__host__ __device__ constexpr bool gradient(int k) { return k!=3 && k!=6 && k!=7; }
__host__ __device__ constexpr int functions(int k) { return k==11 ? 4:lp8::stokes(k) ? 7:terms(k); }
// The numbers at each edge node for the integrals of 1/R^3 and 1/R^5
__host__ __device__ constexpr int edge_values(int k) { return k==4 ? 1:k==9 ? nv:k==10 ? 3:k==12 ? 2:k==13 ? 5:0; }
__host__ __device__ constexpr int row_length(int k) { return nb+(gradient(k) ? ne:0); }
__host__ __device__ constexpr int values_at(int k) { return rows(k)*terms(k)*row_length(k); }
// A patch's fit after step 4, and a target's results after step 7: as of order 8
__host__ __device__ constexpr int fit_size(int k) { return quaternion(k) ? (k==2 ? 3:1)*quaternion_size:values_at(k)+edge_values(k)*ne; }
__host__ __device__ constexpr int result_size(int k) { return lp8::helmholtz(k) ? rows(k)*nv+3:lp8::outputs(k); }

template<class F> __device__ inline V3<double> interpolate(const double *p,F f)
{
    V3<double> s{0,0,0};
    for(int j=0;j<nv;++j) s=s+p[j]*f(j);
    return s;
}
// g = grad(h_j)_i n_j-n div h, and div h, of the surface gradient of h at the nodes: stokes_g of orders/vr4.f90
struct Slopes { V3<double> g; double div; };
template<class F,class G> __device__ inline Slopes surface_slopes(const Tables& t,const G& p,int i,F h)
{
    const V3<double> n=load<double>(p.n[i]),u=load<double>(p.du[i]),v=load<double>(p.dv[i]);
    const V3<double> hu=interpolate(t.du[i],h),hv=interpolate(t.dv[i],h);
    const double over=1/dot(cross(u,v),n);
    const V3<double> a=over*cross(v,n),b=over*cross(n,u);
    const double div=dot(a,hu)+dot(b,hv);
    return {dot(hu,n)*a+dot(hv,n)*b-div*n,div};
}

// The right sides of a kernel for the harmonic polynomials: b(25,functions) has the values at the nodes, the slopes along the normals there and the
// values at the edge nodes fit_node, and v(12,edge_values) what the integrals of 1/R^3 and 1/R^5 take. qa4_sto3d_build_fit_r64 has the formulas.
template<int kernel,class T,class G> __device__ inline void right_sides(const Tables& t,const G& p,const float *sigma,double *b,int width,T *v)
{
    constexpr int F=functions(kernel);
    const auto at=[&](int i,int f) -> double& { return b[i*width+f]; };
    for(int i=0;i<nb;++i) for(int f=0;f<F;++f) at(i,f)=0;
    if constexpr(!lp8::stokes(kernel)) {
        constexpr bool single=kernel==3 || kernel==7 || kernel==8;
        for(int f=0;f<F;++f) {
            const auto density=[&](int j) { return F==1 ? double(sigma[j]):j==f ? 1.:0.; };
            for(int j=0;j<nv;++j) at(single ? nv+j:j,f)=single ? -density(j):density(j);
            if constexpr(!single) for(int i=0;i<ne;++i) {
                double s=0;
                for(int j=0;j<nv;++j) s+=t.edge_p[i][j]*density(j);
                if(fit_row(i)>=0) at(fit_row(i),f)=s;
                if constexpr(edge_values(kernel)>0) v[f*ne+i]=T(s);
            }
        }
    } else {
        V3<double> f[nv],h[nv];
        const auto node=[&](int j) { return load<double>(p.x[j]); };
        const auto normal=[&](int j) { return load<double>(p.n[j]); };
        const auto put=[&](int i,int first,V3<double> a) { at(i,first)+=a.x; at(i,first+1)+=a.y; at(i,first+2)+=a.z; };
        for(int j=0;j<nv;++j) {
            const V3<double> s=load<double>(sigma+3*j);
            f[j]={dot(load<double>(p.rotation[0]),s),dot(load<double>(p.rotation[1]),s),dot(load<double>(p.rotation[2]),s)};
        }
        const auto density=[&](int j) { return f[j]; };
        for(int j=0;j<nv;++j) if constexpr(kernel==RRQ8_STO_DLP || kernel==RRQ8_STO_DLPN) h[j]=surface_slopes(t,p,j,density).g; else h[j]=f[j];
        if constexpr(kernel==RRQ8_STO_SLP) {
            for(int j=0;j<nv;++j) { put(nv+j,0,-1.*f[j]); at(nv+j,3)=-dot(node(j),f[j]); }
        } else if constexpr(kernel==RRQ8_STO_DLP) {
            for(int j=0;j<nv;++j) {
                put(j,0,f[j]);
                at(j,3)=dot(node(j),f[j]);
                at(nv+j,3)=dot(normal(j),f[j]);
                put(nv+j,4,-1.*h[j]);
            }
            for(int i=0;i<ne;++i) {
                const V3<double> a=interpolate(t.edge_p[i],density);
                v[i]=T(a.x); v[ne+i]=T(a.y); v[2*ne+i]=T(a.z);
                if(fit_row(i)>=0) { put(fit_row(i),0,a); at(fit_row(i),3)=dot(load<double>(p.node[i]),a); }
            }
        } else {
            // traction_data: the SLPn has the density for h
            constexpr bool slpn=kernel==RRQ8_STO_SLPN;
            constexpr double twice=slpn ? 1:2;
            constexpr int first=slpn ? 0:3;                    // where p and s are in v
            const auto field=[&](int j) { return h[j]; };
            for(int j=0;j<nv;++j) {
                const V3<double> n=normal(j),x=node(j),a=field(j);
                const double s=dot(n,a),slope=surface_slopes(t,p,j,field).div-surface_slopes(t,p,j,normal).div*s;
                at(j,0)=s;
                at(nv+j,0)=slope;
                put(j,1,twice*s*x);
                put(nv+j,1,twice*slope*x+a-twice*s*n);
                put(nv+j,4,a);
                if constexpr(!slpn) { put(j,1,-1.*f[j]); put(j,4,-1.*f[j]); }
            }
            for(int i=0;i<ne;++i) {
                const V3<double> n=interpolate(t.edge_p[i],normal),a=interpolate(t.edge_p[i],field),fe=interpolate(t.edge_p[i],density);
                const double s=dot(n,a);
                v[first*ne+i]=T(dot(load<double>(p.slope[i]),cross(n,a)));
                v[(first+1)*ne+i]=T(s);
                if constexpr(!slpn) { v[i]=T(fe.x); v[ne+i]=T(fe.y); v[2*ne+i]=T(fe.z); }
                const int row=fit_row(i);
                if(row<0) continue;
                at(row,0)=s;
                put(row,1,twice*s*load<double>(p.node[i]));
                if constexpr(!slpn) { put(row,1,-1.*fe); put(row,4,-1.*fe); }
            }
        }
    }
}

// Adds sign times the derivative of the function phi(b) along axis d to a row, with tau x grad phi over R on the edges
template<class T,class P,class G> __device__ inline void add_gradient(P phi,const G& p,int d,double sign,T *row)
{
    for(int k=0;k<=3;++k) for(int j=0;j<=k;++j) {
        const int i=k-j;
        row[even(i,j)]+=T(sign*(d==0 ? (i+1)*phi(even(i+1,j)):d==1 ? (j+1)*phi(even(i,j+1)):phi(odd(i,j))));
        if(k==3) continue;
        row[odd(i,j)]+=T(sign*(d==0 ? (i+1)*phi(odd(i+1,j)):d==1 ? (j+1)*phi(odd(i,j+1)):
                               -(i+2)*(i+1)*phi(even(i+2,j))-(j+2)*(j+1)*phi(even(i,j+2))));
    }
    const V3<double> axis{d==0 ? 1.:0.,d==1 ? 1.:0.,d==2 ? 1.:0.};
    for(int i=0;i<ne;++i) {
        double h[nb],s=0;
        harmonic_basis<false>(load<double>(p.node[i]),h);
        harmonic_slopes(h,cross(axis,load<double>(p.slope[i])),[&](int b,double v,int) { s+=phi(b)*v; });
        row[nb+i]+=T(sign*s);
    }
}

// The harmonic fits of a patch, by the threads of a block. a(25,25+functions) is shared.
template<int kernel,class T,class G> __device__ inline bool harmonic_fit(const Tables& t,const G& p,const float *sigma,double *a,T *fit)
{
    constexpr int F=functions(kernel),width=nb+F,Q=terms(kernel),length=row_length(kernel);
    const int me=threadIdx.x;
    if(!me) right_sides<kernel>(t,p,sigma,a+nb,width,fit+values_at(kernel));
    for(int i=me;i<nb;i+=blockDim.x) {
        double h[nb],*row=a+i*width;
        harmonic_basis<true>(load<double>(i<2*nv ? p.x[i%nv]:p.node[fit_node(i-2*nv)]),h);
        if(i<nv || i>=2*nv) for(int b=0;b<nb;++b) row[b]=h[b];
        else harmonic_slopes(h,load<double>(p.n[i-nv]),[&](int b,double s,int) { row[b]=s; });
    }
    const bool regular=solve(nb,F,a);
    for(int k=me;k<rows(kernel)*Q;k+=blockDim.x) {
        const int o=k/Q,q=k%Q;
        T *row=fit+k*length;
        const auto phi=[&](int f) { return [=](int b) { return a[b*width+nb+f]; }; };
        const auto value=[&](int f) { for(int b=0;b<nb;++b) row[b]=T(phi(f)(b)); };
        const auto slope=[&](int f,int d,double sign) { add_gradient(phi(f),p,d,sign,row); };
        for(int b=0;b<length;++b) row[b]=0;
        if constexpr(kernel==RRQ8_STO_SLP || kernel==RRQ8_STO_DLP) {
            if(q) slope(q-1,o,-1);
            else { value(kernel==RRQ8_STO_SLP ? o:4+o); slope(3,o,1); }
        } else if constexpr(lp8::stokes(kernel)) {
            if(q) { slope(q,o,-1); slope(4+o,q-1,-1); }
            else slope(0,o,1);
        } else if(gradient(kernel) && o<3) slope(q,o,1);
        else value(q);
        if constexpr(kernel==RRQ8_STO_DLP) if(!q) for(int i=0;i<ne;++i) {
            const T *v=fit+values_at(kernel);
            const V3<double> w=cross(V3<double>{double(v[i]),double(v[ne+i]),double(v[2*ne+i])},load<double>(p.slope[i]));
            row[nb+i]+=T(o==0 ? w.x:o==1 ? w.y:w.z);
        }
    }
    return regular;
}
}
