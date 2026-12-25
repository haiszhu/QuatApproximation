// Order 8: harmonics and the quaternion LU of the fit, for device code. The CPU has them in
// edges_vr8.c and fit_vr8.c.
#pragma once
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstring>

namespace qa8 {
constexpr int nv=36,nf=55,ng=24;                       // VR8 nodes, VR10 nodes of the fit, edge nodes
constexpr int nmax=10,nh=nmax*nmax,nhmax=(nmax+1)*(nmax+1);   // harmonics up to degree 9 and 10
constexpr double inv4pi=0.079577471545947667884441881686257181;

template<class A,class B> __device__ inline auto dot(const A *a,const B *b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
template<class T> __device__ inline void cross(const T *a,const T *b,T *c)
{
    c[0]=a[1]*b[2]-a[2]*b[1]; c[1]=a[2]*b[0]-a[0]*b[2]; c[2]=a[0]*b[1]-a[1]*b[0];
}
// r = a b for quaternions
template<class T> __device__ inline void multiply(T *r,const T *a,const T *b)
{
    r[0]=a[0]*b[0]-a[1]*b[1]-a[2]*b[2]-a[3]*b[3];
    r[1]=a[0]*b[1]+a[1]*b[0]+a[2]*b[3]-a[3]*b[2];
    r[2]=a[0]*b[2]-a[1]*b[3]+a[2]*b[0]+a[3]*b[1];
    r[3]=a[0]*b[3]+a[1]*b[2]-a[2]*b[1]+a[3]*b[0];
}
// r -= a b, a chain of fused products
template<class T> __device__ inline void subtract(T *r,const T *a,const T *b)
{
    r[0]=r[0]-a[0]*b[0]+a[1]*b[1]+a[2]*b[2]+a[3]*b[3];
    r[1]=r[1]-a[0]*b[1]-a[1]*b[0]-a[2]*b[3]+a[3]*b[2];
    r[2]=r[2]-a[0]*b[2]+a[1]*b[3]-a[2]*b[0]-a[3]*b[1];
    r[3]=r[3]-a[0]*b[3]-a[1]*b[2]+a[2]*b[1]-a[3]*b[0];
}

// An array of one patch or target, interleaved with those of others.
template<class T> struct Lane {
    T *p; size_t stride;
    __device__ inline T& operator[](size_t i) const { return p[i*stride]; }
    __device__ inline Lane operator+(size_t i) const { return {p+i*stride,stride}; }
};

// steps(121): 1/(l^2-m^2) at l^2+k with m=(k+1)/2, and last -1/(2l)
template<class T> void harmonic_steps(T *steps)
{
    for(int l=0;l<=nmax;++l) for(int k=0;k<=2*l;++k) {
        const int m=(k+1)/2;
        steps[l*l+k]=T(m<l ? 1./(l*l-m*m):-.5/(l ? l:1));
    }
}

// ---- Harmonics ----
// B(n,m) packed as real m=0, then real and imaginary parts for m=1..n, at n*n,
// n*n+2m-1 and n*n+2m, with polar axis 1.
// steps come from harmonic_steps.
template<class T> __device__ inline void harmonics(int L,const T *steps,T x,T y,T z,T *b)
{
    const T r2=x*x+y*y+z*z;
    b[0]=1;
    if(!L) return;
    b[1]=x; b[2]=T(-.5)*y; b[3]=T(-.5)*z;
    for(int l=2;l<=L;++l) {
        T *c=b+l*l;
        const T *p=b+(l-1)*(l-1),*q=b+(l-2)*(l-2);
        for(int k=0;k<2*l-3;++k) {
            c[k]=steps[l*l+k]*(T(2*l-1)*x*p[k]-r2*q[k]);
        }
        const T re=p[2*l-3],im=p[2*l-2],s=steps[l*l+2*l];
        c[2*l-3]=x*re; c[2*l-2]=x*im;
        c[2*l-1]=s*(y*re-z*im); c[2*l]=s*(y*im+z*re);
    }
}

// w = -d.(y x grad) B for degree n, from B at the same point
template<class T> __device__ inline void rotate_degree(int n,const T *d,const T *b,T *out)
{
    if(!n) { out[0]=0; return; }
    const T y1=d[0],y2=d[1],y3=d[2];
    out[0]=T(-(n+1))*(y3*b[1]-y2*b[2]);
    for(int m=1;m<=n;++m) {
        const T *re=b+2*m-1,*im=re+1;
        const T up=m<n ? T(-.5)*(n+m+1):T(0),dn=T(-.5)*(n-m+1);
        const T pr=m<n ? re[2]:T(0),pi_=m<n ? im[2]:T(0),qr=m>1 ? re[-2]:b[0],qi=m>1 ? im[-2]:T(0);
        out[2*m-1]=up*(y3*pr-y2*pi_)-dn*(y3*qr+y2*qi)+m*y1*im[0];
        out[2*m]=up*(y3*pi_+y2*pr)-dn*(y3*qi-y2*qr)-m*y1*re[0];
    }
}

// Coefficients g(3,k), k<N^2, of the gradient of sum c_k B_k, degrees 1 to N.
template<class T,class C,class G> __device__ inline void gradient_coefficients(int N,C c,G g)
{
    for(int k=0;k<N*N;++k) for(int a=0;a<3;++a) g(a,k)=0;
    for(int n=1;n<=N;++n) {
        const int o=(n-1)*(n-1),i=n*n;
        const auto re=[&](int m) { return o+(m ? 2*m-1:0); };
        const auto im=[&](int m) { return o+2*m; };
        const T c0=c(i);
        g(0,re(0))+=c0;
        if(n>1) { g(1,re(1))+=c0; g(2,im(1))+=c0; }
        for(int m=1;m<=n;++m) {
            const T a=c(i+2*m-1),b=c(i+2*m),ha=T(.5)*a,hb=T(.5)*b;
            if(m<n) { g(0,re(m))+=a; g(0,im(m))+=b; }
            if(m+1<n) { g(1,re(m+1))+=ha; g(1,im(m+1))+=hb; g(2,im(m+1))+=ha; g(2,re(m+1))-=hb; }
            g(1,re(m-1))-=ha;
            g(2,re(m-1))-=hb;
            if(m>1) { g(1,im(m-1))-=hb; g(2,im(m-1))+=ha; }
        }
    }
}

// ---- Quaternion fit ----
// a(4,55,55) by columns. Row i of the columns n! grad(Im B(n,m)), pure vectors.
template<class T> __device__ inline void fit_row(int i,const T *b,Lane<T> a)
{
    int k=0;
    T f=1;
    for(int n=1;n<=nmax;++n) {
        f*=n;
        const T *o=b+(n-1)*(n-1),h=T(.5)*f;
        for(int m=1;m<=n;++m,++k) {
            const T im0=m<n ? o[2*m]:T(0),imp=m+1<n ? o[2*m+2]:T(0),rep=m+1<n ? o[2*m+1]:T(0);
            const T imm=m>1 ? o[2*m-2]:T(0),rem=m>1 ? o[2*m-3]:o[0];
            const Lane<T> q=a+4*(size_t(k)*nf+i);
            q[0]=0; q[1]=f*im0; q[2]=h*(imp-imm); q[3]=-h*(rep+rem);
        }
    }
}
template<class T> __device__ inline void load(Lane<T> a,int row,int col,T *q)
{
    const Lane<T> p=a+4*(size_t(col)*nf+row);
    for(int c=0;c<4;++c) q[c]=p[c];
}
template<class T> __device__ inline void store(Lane<T> a,int row,int col,const T *q)
{
    const Lane<T> p=a+4*(size_t(col)*nf+row);
    for(int c=0;c<4;++c) p[c]=q[c];
}
// Positive numbers in the order of their bits.
template<class T> __device__ inline long long bits(T a)
{
    const double d=a;
    long long n;
    std::memcpy(&n,&d,sizeof n);
    return n;
}
// The team walks an n by m block, w entries apart. body(i,j) with i<n, j<m.
template<class Team,class F> __device__ inline void share(const Team& team,int n,int m,F body)
{
    if(n<1) return;
    const int di=team.size()%n,dj=team.size()/n;
    for(int i=team.id()%n,j=team.id()/n;j<m;j+=dj) {
        body(i,j);
        i+=di;
        if(i>=n) { i-=n; ++j; }
    }
}
// LU with partial pivoting. The diagonal gets the inverses of the pivots. perm and
// key(55) belong to the team.
template<class T,class Team> __device__ inline bool factor(const Team& team,Lane<T> a,int *perm,long long *key)
{
    const int t=team.id(),w=team.size();
    for(int k=0;k<nf;++k) {
        for(int i=k+t;i<nf;i+=w) {
            T q[4];
            load(a,i,k,q);
            key[i]=bits(q[0]*q[0]+q[1]*q[1]+q[2]*q[2]+q[3]*q[3]);
        }
        team.sync();
        int p=k;
        for(int i=k+1;i<nf;++i) if(key[i]>key[p]) p=i;
        if(!(key[p]>0 && key[p]<0x7ff0000000000000LL)) return false;
        for(int j=t;j<nf;j+=w) {
            T q[4],u[4];
            load(a,p,j,u);
            if(p!=k) { load(a,k,j,q); store(a,p,j,q); }
            if(j==k) {
                const T s=u[0]*u[0]+u[1]*u[1]+u[2]*u[2]+u[3]*u[3];
                const T h=1/s;
                u[0]*=h;
                for(int c=1;c<4;++c) u[c]*=-h;
                perm[k]=p;
            }
            store(a,k,j,u);
        }
        team.sync();
        T pivot[4];
        load(a,k,k,pivot);
        for(int i=k+1+t;i<nf;i+=w) {
            T q[4],l[4];
            load(a,i,k,q);
            multiply(l,q,pivot);
            store(a,i,k,l);
        }
        team.sync();
        share(team,nf-1-k,nf-1-k,[&](int i,int j) {
            T l[4],u[4],q[4];
            load(a,k+1+i,k,l); load(a,k,k+1+j,u); load(a,k+1+i,k+1+j,q);
            subtract(q,l,u);
            store(a,k+1+i,k+1+j,q);
        });
        team.sync();
    }
    return true;
}
// A x = b in place for all columns of x(4,55,columns)
template<class T,class Team> __device__ inline void solve(const Team& team,Lane<T> a,const int *perm,Lane<T> x,int columns)
{
    const auto eliminate=[&](int k,int i,int r) {
        T l[4],u[4],q[4];
        load(a,i,k,l); load(x,k,r,u); load(x,i,r,q);
        subtract(q,l,u);
        store(x,i,r,q);
    };
    for(int r=team.id();r<columns;r+=team.size()) for(int k=0;k<nf;++k) if(perm[k]!=k) {
        T q[4],u[4];
        load(x,k,r,q); load(x,perm[k],r,u); store(x,k,r,u); store(x,perm[k],r,q);
    }
    team.sync();
    for(int k=0;k<nf-1;++k) {
        share(team,nf-1-k,columns,[&](int i,int r) { eliminate(k,k+1+i,r); });
        team.sync();
    }
    for(int k=nf-1;k>=0;--k) {
        for(int r=team.id();r<columns;r+=team.size()) {
            T q[4],l[4],u[4];
            load(x,k,r,q); load(a,k,k,l);
            multiply(u,l,q);
            store(x,k,r,u);
        }
        team.sync();
        share(team,k,columns,[&](int i,int r) { eliminate(k,i,r); });
        team.sync();
    }
}
// The four fields of F = sum n! grad(Im B(n,m)) a(n,m), of degree 9: put(c,k) is a reference.
template<class T,class P> __device__ inline void monogenic(Lane<T> x,int r,P put)
{
    for(int c=0;c<4;++c) for(int k=0;k<nh;++k) put(c,k)=0;
    int k=0;
    T f=1;
    for(int n=1;n<=nmax;++n) {
        f*=n;
        const int o=(n-1)*(n-1);
        const T h=T(.5)*f;
        for(int m=1;m<=n;++m,++k) {
            T v[4];
            load(x,k,r,v);
            const T d1[4]={-f*v[1],f*v[0],-f*v[3],f*v[2]},d2[4]={-h*v[2],h*v[3],h*v[0],-h*v[1]},
                    d3[4]={-h*v[3],-h*v[2],h*v[1],h*v[0]};
            for(int c=0;c<4;++c) {
                if(m<n) put(c,o+2*m)+=d1[c];
                if(m+1<n) { put(c,o+2*m+2)+=d2[c]; put(c,o+2*m+1)-=d3[c]; }
                if(m>1) { put(c,o+2*m-2)-=d2[c]; put(c,o+2*m-3)-=d3[c]; }
                else put(c,o)-=d3[c];
            }
        }
    }
}
}
