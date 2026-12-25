// Order 8: the Stokes layers from the four fields of the fit, for device code. The CPU has
// them in edges_vr8.c.
#pragma once
#include "fit_vr8.cuh"

namespace qa8 {
constexpr int traces=3*nv+ng;                          // rows of the trace map
__host__ __device__ constexpr int maps_size(Layer k) { return !stokes(k) || potential(k) ? 0:traces*nv+13*nv+3*ng+3*nh; }

// After fit_patch of the 36 modes, for all layers but the SLP: maps with the edge values and
// the surface gradients of the nodal densities, and for the tractions those of the normal.
template<class T,Layer layer,class Team> __device__ inline void fit_maps(const Team& team,const Tables<T>& tab,const Local<T>& p,const Work<T>& work,T *maps)
{
    const Lane<T> F=work.F;
    const int me=team.id(),w=team.size();
    T b[nhmax];
    for(int i=me;i<ng;i+=w) {
        harmonics(nmax-1,tab.steps,p.edge[i][0],p.edge[i][1],p.edge[i][2],b);
        // Edge values of the nodal densities.
        T *t=maps+size_t(3*nv+i)*nv,val[nv];
        for(int s=0;s<nv;++s) { val[s]=0; for(int k=0;k<nh;++k) val[s]+=b[k]*F[size_t(k)*nv+s]; }
        for(int j=0;j<nv;++j) { T sum=0; for(int s=0;s<nv;++s) sum+=val[s]*tab.koorn_u[j][s]; t[j]=sum; }
    }
    // Surface gradients of the nodal densities at the nodes, and those of the normal.
    T *dn=maps+traces*nv,*kappa=dn+9*nv,*en=kappa+nv,*modes=en+3*ng,*q=modes+3*nv;   // q(100,3) is the fit of the normal
    if constexpr(layer!=Layer::sto3ddlp) {
        for(int s=me;s<nv;s+=w) for(int c=0;c<3;++c) {
            T sum=0;
            for(int j=0;j<nv;++j) sum+=tab.koorn_u[j][s]*p.n[j][c];
            modes[3*s+c]=sum;
        }
        team.sync();
        for(int k=me;k<nh;k+=w) {
            T v[3]={0,0,0};
            for(int s=0;s<nv;++s) {
                const T *n=modes+3*s,f0=F[size_t(k)*nv+s],f1=F[(size_t(nh)+k)*nv+s],f2=F[(size_t(2*nh)+k)*nv+s],f3=F[(size_t(3*nh)+k)*nv+s];
                v[0]+=f0*n[0]+f2*n[2]-f3*n[1];
                v[1]+=f0*n[1]+f3*n[0]-f1*n[2];
                v[2]+=f0*n[2]+f1*n[1]-f2*n[0];
            }
            for(int c=0;c<3;++c) q[c*nh+k]=v[c];
        }
        team.sync();
        for(int i=me;i<ng;i+=w) {
            harmonics(nmax-1,tab.steps,p.edge[i][0],p.edge[i][1],p.edge[i][2],b);
            T v[3]={0,0,0};
            for(int c=0;c<3;++c) for(int k=0;k<nh;++k) v[c]+=b[k]*q[c*nh+k];
            using std::sqrt;
            const T s=1/sqrt(dot(v,v));
            for(int c=0;c<3;++c) en[3*i+c]=s*v[c];
        }
    }
    const Lane<T> G=work.P;                         // gradients of the fits of the modes
    for(int i=me;i<nv;i+=w) {
        harmonics(nmax-2,tab.steps,p.x[i][0],p.x[i][1],p.x[i][2],b);
        const T *n=p.n[i];
        T g[nv][3];
        for(int s=0;s<nv;++s) {
            T h[3]={0,0,0};
            for(int a=0;a<3;++a) for(int k=0;k<(nmax-1)*(nmax-1);++k) h[a]+=b[k]*G[(size_t(a)*nh+k)*nv+s];
            const T m=dot(n,h);
            for(int a=0;a<3;++a) g[s][a]=h[a]-m*n[a];
        }
        for(int a=0;a<3;++a) for(int j=0;j<nv;++j) {
            T sum=0;
            for(int s=0;s<nv;++s) sum+=g[s][a]*tab.koorn_u[j][s];
            maps[size_t(3*i+a)*nv+j]=sum;
        }
        if constexpr(layer!=Layer::sto3ddlp) {
            kappa[i]=0;
            for(int c=0;c<3;++c) {
                T u[3][(nmax-1)*(nmax-1)],h[3]={0,0,0};
                gradient_coefficients<T>(nmax-1,[&](int k) { return q[c*nh+k]; },[&](int a,int k) -> T& { return u[a][k]; });
                for(int a=0;a<3;++a) for(int k=0;k<(nmax-1)*(nmax-1);++k) h[a]+=b[k]*u[a][k];
                const T m=dot(n,h);
                for(int a=0;a<3;++a) dn[9*i+3*c+a]=h[a]-m*n[a];
                kappa[i]+=dn[9*i+4*c];
            }
        }
    }
    team.sync();
}

// A quaternion h acts on a vector density v as h0 v + h x v.
template<class T> __device__ inline void action(const T *h,T H[3][3])
{
    H[0][0]=H[1][1]=H[2][2]=h[0];
    H[0][1]=-h[3]; H[0][2]=h[2];
    H[1][0]=h[3];  H[1][2]=-h[1];
    H[2][0]=-h[2]; H[2][1]=h[1];
}
__device__ inline int symmetric(int a,int b) { return a+b+(a && b); }   // of xx,xy,xz,yy,yz,zz

// B(9,36) = rows of the tensor (i,l) for the nodal values of the density, in the
// local frame, from h(4,36) and the tensors w. See the comment of edges_vr8.c.
// Not inline: nvcc 12.4 at -O3 gives wrong DLPn weights when both this and
// line8::tensor_weights are part of one function.
template<class T,Layer layer> __device__ __noinline__ void stokes_rows(const Local<T>& p,const T *maps,const T *x,const T *a,
    const T (*h)[4],const T (*w)[ng],T (*B)[nv])
{
    const T *dn=maps+traces*nv,*kappa=dn+9*nv,*en=kappa+nv;
    if constexpr(layer==Layer::sto3dslp) {
        for(int k=0;k<nv;++k) for(int i=0;i<3;++i) for(int l=0;l<3;++l)
            B[3*i+l][k]=h[k][i+1]*(p.x[k][l]-x[l])+(i==l ? h[k][0]:T(0));
        return;
    } else {
        T out[9][nv];
        const auto add=[&](T (*to)[nv],int row,const T in[9]) {
            const T *t=maps+size_t(row)*nv;
            for(int c=0;c<9;++c) for(int k=0;k<nv;++k) to[c][k]+=in[c]*t[k];
        };
        for(int c=0;c<9;++c) for(int k=0;k<nv;++k) B[c][k]=0;
        if constexpr(layer==Layer::sto3ddlp) {
            for(int k=0;k<nv;++k) {
                T H[3][3],in[9];
                action(h[k],H);
                for(int d=0;d<3;++d) {
                    for(int i=0;i<3;++i) for(int l=0;l<3;++l) in[3*i+l]=(x[l]-p.x[k][l])*H[i][d];
                    add(B,3*k+d,in);
                }
                for(int i=0;i<3;++i) B[4*i][k]-=h[k][0];
            }
            for(int k=0;k<ng;++k) {
                const T *d=p.deriv[k];
                T in[9];
                for(int l=0;l<3;++l) {
                    const T q[3]={w[symmetric(l,0)][k],w[symmetric(l,1)][k],w[symmetric(l,2)][k]};
                    in[l]=d[1]*q[2]-d[2]*q[1];
                    in[3+l]=d[2]*q[0]-d[0]*q[2];
                    in[6+l]=d[0]*q[1]-d[1]*q[0];
                }
                add(B,3*nv+k,in);
            }
        } else {
            constexpr bool dl=layer==Layer::sto3ddlpn;
            const T t=dl ? T(2):T(1);
            const T (*qa)[ng]=dl ? w+3:w;
            for(int k=0;k<nv;++k) {
                const T *n=p.n[k],*y=p.x[k],an=dot(a,n);
                const T d[3]={y[0]-x[0],y[1]-x[1],y[2]-x[2]},lam=t*dot(a,d);
                T H[3][3],hn[3],ha[3],e[3],in[9];
                action(h[k],H);
                for(int i=0;i<3;++i) { hn[i]=dot(H[i],n); ha[i]=dot(H[i],a); }
                const T c=dot(a,hn),kn=lam*kappa[k]+2*t*an;
                for(int l=0;l<3;++l) e[l]=a[l]-kn*n[l];
                for(int m=0;m<3;++m) {
                    for(int i=0;i<3;++i) for(int l=0;l<3;++l) in[3*i+l]=lam*(H[i][m]*n[l]+(l==m ? hn[i]:T(0)));
                    add(B,3*k+m,in);
                }
                for(int i=0;i<3;++i) for(int l=0;l<3;++l)
                    B[3*i+l][k]+=lam*dot(H[i],dn+9*k+3*l)+t*ha[i]*n[l]+hn[i]*e[l]+(i==l ? c:T(0));
            }
            for(int j=0;j<ng;++j) {
                const T *d=p.deriv[j],*n=en+3*j,b[3]={t*qa[0][j],t*qa[1][j],t*qa[2][j]};
                T yn[3],yb[3],in[9];
                cross(d,n,yn);
                cross(d,b,yb);
                for(int i=0;i<3;++i) for(int l=0;l<3;++l) in[3*i+l]=-(b[i]*yn[l]+yb[i]*n[l]);
                add(B,3*nv+j,in);
            }
            if constexpr(dl) {
                // From the density g of the traction of D back to f.
                for(int c=0;c<9;++c) for(int k=0;k<nv;++k) { out[c][k]=B[c][k]; B[c][k]=0; }
                for(int k=0;k<nv;++k) {
                    const T *n=p.n[k];
                    T H[3][3],en1[3],hta[3],in[9];
                    action(h[k],H);
                    for(int i=0;i<3;++i) {
                        en1[i]=out[3*i][k]*n[0]+out[3*i+1][k]*n[1]+out[3*i+2][k]*n[2];
                        hta[i]=a[0]*H[0][i]+a[1]*H[1][i]+a[2]*H[2][i];
                    }
                    for(int d=0;d<3;++d) {
                        for(int i=0;i<3;++i) for(int l=0;l<3;++l)
                            in[3*i+l]=out[3*i+d][k]*n[l]-H[i][d]*a[l]-(i==l ? hta[d]:T(0))-(l==d ? en1[i]:T(0));
                        add(B,3*k+d,in);
                    }
                }
                const T (*ta)[ng]=w+6;
                for(int k=0;k<ng;++k) {
                    const T *d=p.deriv[k],v[3]={w[0][k],w[1][k],w[2][k]},av=dot(a,v);
                    T q[3],ay[3],in[9];
                    cross(v,d,q);
                    cross(a,d,ay);
                    const T ap=dot(a,q);
                    for(int i=0;i<3;++i) {
                        T M[3],my[3];
                        for(int l=0;l<3;++l) M[l]=-6*ta[symmetric(i,l)][k];
                        M[i]+=av;
                        cross(M,d,my);
                        for(int l=0;l<3;++l) in[3*i+l]=my[l]+v[i]*ay[l]-q[i]*a[l]-(i==l ? ap:T(0));
                    }
                    add(B,3*nv+k,in);
                }
            }
        }
    }
}

// The four densities y.f and f of the SLP, in the local frame, at VR8 node l
template<class T,class A> __device__ inline void sto3dslp_densities(const Local<T>& p,int l,const A *f,T *d)
{
    T v[3]={0,0,0};
    for(int c=0;c<3;++c) for(int k=0;k<3;++k) v[c]+=p.R[c][k]*T(f[k]);
    d[0]=dot(p.x[l],v);
    for(int c=0;c<3;++c) d[c+1]=v[c];
}
// and the velocity at the local target x from their fields h(4,4)
template<class T> __device__ inline void sto3dslp_velocity(const Local<T>& p,const T *x,const T (*h)[4],T *u)
{
    T v[3];
    for(int i=0;i<3;++i) v[i]=h[0][i+1]+h[i+1][0]-(x[0]*h[i+1][1]+x[1]*h[i+1][2]+x[2]*h[i+1][3]);
    for(int c=0;c<3;++c) u[c]=T(inv4pi)*T(.5)/p.alpha*(p.R[0][c]*v[0]+p.R[1][c]*v[1]+p.R[2][c]*v[2]);
}

// row(36,3,3) in global axes at the local target x with the normal a, from nodal_rows
template<class T,class A,Layer layer> __device__ inline void sto3d_rows(const Local<T>& p,const T *maps,const T *x,const T *a,const T (*lap)[nv],
    const T (*w)[ng],Lane<A> row)
{
    T h[nv][4],B[9][nv];
    for(int j=0;j<nv;++j) for(int k=0;k<4;++k) h[j][k]=lap[k][j];
    stokes_rows<T,layer>(p,maps,x,a,h,w,B);
    const T f=T(inv4pi)*(layer==Layer::sto3dslp ? T(.5)/p.alpha:layer==Layer::sto3ddlp ? p.orientation:
                         layer==Layer::sto3ddlpn ? p.orientation*p.alpha:T(1));
    for(int j=0;j<nv;++j) {
        T C[3][3];
        for(int i=0;i<3;++i) for(int l=0;l<3;++l)
            C[i][l]=f*(B[3*i][j]*p.R[0][l]+B[3*i+1][j]*p.R[1][l]+B[3*i+2][j]*p.R[2][l]);
        for(int i=0;i<3;++i) for(int l=0;l<3;++l)
            row[size_t(3*i+l)*nv+j]=A(p.R[0][i]*C[0][l]+p.R[1][i]*C[1][l]+p.R[2][i]*C[2][l]);
    }
}
}
