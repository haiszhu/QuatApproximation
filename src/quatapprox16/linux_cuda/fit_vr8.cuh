// Order 8: the fit of densities on a patch and the integrals that give their layers at a
// target, for device code. The CPU has them in orders/vr8.f90 and edges_vr8.c.
//
// F = [F0,f] is a left-monogenic field of degree 9 through the 55 VR10 nodes. The layer of a
// density is a sum over harmonics of the target, weights of 1/R on the edges and, for the
// DLPn, weights of r/R^3.
#pragma once
#include "quaternion_vr8.cuh"

namespace qa8 {
// lap3ddlpn_dlp has the DLP as a fourth row. The Stokes layers have the four fields.
enum class Layer { lap3dslp,lap3dslpn,lap3ddlp,lap3ddlpn,lap3ddlpn_dlp,sto3dslp,sto3dslpn,sto3ddlp,sto3ddlpn };
__host__ __device__ constexpr bool stokes(Layer k) { return k>=Layer::sto3dslp; }
__host__ __device__ constexpr bool potential(Layer k) { return k==Layer::lap3dslp || k==Layer::sto3dslp; }
__host__ __device__ constexpr bool gradient(Layer k) { return k==Layer::lap3ddlpn || k==Layer::lap3ddlpn_dlp; }   // of the DLP
__host__ __device__ constexpr int rows(Layer k)
{
    return k==Layer::lap3dslp || k==Layer::lap3ddlp ? 1:k==Layer::lap3dslpn || k==Layer::lap3ddlpn ? 3:4;
}
// Degree of the harmonics and the number of integrals of a target
__host__ __device__ constexpr int degree(Layer k) { return potential(k) ? 10:k==Layer::lap3ddlpn ? 8:9; }
__host__ __device__ constexpr int integrals(Layer k) { return (degree(k)+1)*(degree(k)+1)+(gradient(k) ? 4:1)*ng; }
__host__ __device__ constexpr int moments(Layer k) { return 2*degree(k)*(degree(k)+1); }
__host__ __device__ constexpr int coefficients(Layer k,int columns) { return integrals(k)*rows(k)*columns; }

// Tables in the precision of the fit: fit_interp takes VR8 values to the nodes of the fit,
// fit_modes are the Koornwinder polynomials there, koorn_u takes VR8 values to
// coefficients and koorn_v back.
template<class T> struct Tables { T steps[nhmax],koorn_u[nv][nv],koorn_v[nv][nv],fit_interp[nv][nf],fit_modes[nv][nf]; };

// A patch in the frame of the fit: VR8 nodes and oriented normals, edge nodes and dx/dt. R and
// alpha are the rotation and the scale of the frame, orientation is the side of the normals.
template<class T> struct Local { const T (*x)[3],(*n)[3],(*edge)[3],(*deriv)[3],(*R)[3]; T alpha,orientation; };

// Moments z(m,node) of alpha and beta at one edge node, the products that carry
// the integrals from degree h to h+1. s holds B(y) and w = -d.(y x grad) B(y).
template<class T> __device__ inline void edge_table(int N,const T *d,const T *s,const T *w,T *z)
{
    const T y1=d[0],y2=T(.5)*d[1],y3=T(.5)*d[2];
    for(int h=0;h<N;++h) {
        const T *b=s+h*h,*c=w+h*h,v=h ? T(1)/T(h):T(0);
        const auto re=[&](int j) { return j>h ? T(0):j ? b[2*j-1]:b[0]; };
        const auto im=[&](int j) { return j>h || !j ? T(0):b[2*j]; };
        *z++=v*c[0]-2*(y2*im(1)-y3*re(1));
        *z++=y1*re(0)+2*(y2*re(1)+y3*im(1));
        for(int j=1;j<=h+1;++j) {
            const T ur=y2*re(j+1)+y3*im(j+1),ui=y2*im(j+1)-y3*re(j+1);
            const T lr=y2*re(j-1)-y3*im(j-1),li=y2*im(j-1)+y3*re(j-1);
            *z++=(j>h ? T(0):v*c[2*j-1])-(ui+li);
            *z++=(j>h ? T(0):v*c[2*j])+(ur+lr);
            if(j>h) break;
            *z++=li-ui-y1*im(j);
            *z++=y1*re(j)+ur-lr;
        }
    }
}

// Scratch of fit_patch, which the team shares. F and P keep the fields of the fits.
template<class T> struct Work {
    Lane<T> A;                                         // (4,55,55)
    int *perm;                                         // (55)
    long long *key;                                    // (55)
    Lane<T> X,F,P;                                     // of the sizes below
};
__host__ __device__ constexpr int right_side(int columns) { return 4*nf*columns; }
__host__ __device__ constexpr int field(int columns) { return 4*nh*columns; }
__host__ __device__ constexpr int second_field(Layer k,int columns) { return (potential(k) ? 4*nhmax:3*nh)*columns; }

// Fits M densities of one patch. tables(moments,24) carry the integrals of a target, and
// coef(M,rows,integrals) take them to the values of the layer. The densities are the 36
// Koornwinder modes, or for M<36 density(l,s) at the VR8 nodes l.
// Returns 0, or 1 for a singular fit.
template<class T,Layer layer,int M,class Team,class D>
__device__ inline int fit_patch(const Team& team,const Tables<T>& tab,const Local<T>& p,D density,const Work<T>& work,T *tables,T *coef)
{
    constexpr int N=degree(layer),nb=(N+1)*(N+1),K=rows(layer),nm=moments(layer);
    constexpr bool slp=layer==Layer::lap3dslp,slpn=layer==Layer::lap3dslpn,dlp=layer==Layer::lap3ddlp,dlpn=gradient(layer);
    constexpr bool sto=stokes(layer),single=slp || slpn || layer==Layer::sto3dslp;
    constexpr bool pot=potential(layer),modal=M==nv;
    const Lane<T> A=work.A,X=work.X,F=work.F,P=work.P; // P or the gradient of F0
    const int me=team.id(),w=team.size();
    T b[nhmax],bw[nhmax];

    // 1. Fit the columns at the VR10 nodes.
    for(int i=me;i<nf;i+=w) {
        T y[3]={0,0,0};
        for(int l=0;l<nv;++l) for(int c=0;c<3;++c) y[c]+=tab.fit_interp[l][i]*p.x[l][c];
        harmonics(nmax-1,tab.steps,y[0],y[1],y[2],b);
        fit_row(i,b,A);
        for(int s=0;s<M;++s) {
            T q[4]={0,0,0,0};
            if constexpr(single || !modal) for(int l=0;l<nv;++l) {
                T v;
                if constexpr(modal) v=tab.fit_interp[l][i]*tab.koorn_v[s][l];
                else v=tab.fit_interp[l][i]*density(l,s);
                if constexpr(single) for(int c=0;c<3;++c) q[c+1]+=v*p.n[l][c];
                else q[0]+=v;
            } else q[0]=tab.fit_modes[s][i];
            store(X,i,s,q);
        }
    }
    team.sync();
    if(!factor(team,A,work.perm,work.key)) return 1;
    solve(team,A,work.perm,X,M);
    for(int s=me;s<M;s+=w) monogenic(X,s,[&](int c,int k) -> T& { return F[(size_t(c)*nh+k)*M+s]; });
    if constexpr(pot) {
        // Phi - Psi: the gradients of Phi are F and Psi is the monogenic fit of its trace.
        for(int s=me;s<M;s+=w) for(int c=0;c<4;++c) {
            for(int k=nh;k<nhmax;++k) P[(size_t(c)*nhmax+k)*M+s]=0;
            T f=1;
            for(int n=1,k=0;n<=nmax;++n) {
                f*=n;
                for(int m=1;m<=n;++m,++k) P[(size_t(c)*nhmax+n*n+2*m)*M+s]=f*X[4*(size_t(s)*nf+k)+c];
            }
        }
        team.sync();
        // The coefficients of Phi are kept in P while X takes its trace.
        for(int i=me;i<nf;i+=w) {
            T y[3]={0,0,0};
            for(int l=0;l<nv;++l) for(int c=0;c<3;++c) y[c]+=tab.fit_interp[l][i]*p.x[l][c];
            harmonics(nmax,tab.steps,y[0],y[1],y[2],b);
            for(int s=0;s<M;++s) {
                T q[4]={0,0,0,0};
                for(int n=1;n<=nmax;++n) for(int m=1;m<=n;++m) for(int c=0;c<4;++c)
                    q[c]+=b[n*n+2*m]*P[(size_t(c)*nhmax+n*n+2*m)*M+s];
                store(X,i,s,q);
            }
        }
        team.sync();
        solve(team,A,work.perm,X,M);
        for(int s=me;s<M;s+=w) {
            T psi[4][nh];
            monogenic(X,s,[&](int c,int k) -> T& { return psi[c][k]; });
            for(int c=0;c<4;++c) for(int n=0;n<nmax;++n) for(int k=n*n;k<(n+1)*(n+1);++k) {
                // Phi has only the imaginary parts of the orders m>0.
                const bool own=k>n*n && !((k-n*n)%2);
                const Lane<T> v=P+((size_t(c)*nhmax+k)*M+s);
                v[0]=(own ? v[0]:T(0))-psi[c][k];
            }
        }
    }
    if constexpr(dlpn || (sto && !pot)) {
        team.sync();
        for(int s=me;s<M;s+=w)
            gradient_coefficients<T>(nmax-1,[&](int k) { return F[size_t(k)*M+s]; },
                [&](int a,int k) -> T& { return P[(size_t(a)*nh+k)*M+s]; });
    }
    team.sync();

    // 2. Coefficients of the harmonics of the target.
    const T scale=T(inv4pi)*(dlp || dlpn ? -p.orientation:T(1))
        *(slp ? 1/p.alpha:dlpn ? p.alpha:T(1));
    const auto turn=[&](T w0,T w1,T w2,int k) { return scale*(p.R[0][k]*w0+p.R[1][k]*w1+p.R[2][k]*w2); };
    const T value_scale=-T(inv4pi)*p.orientation;       // of the DLP row beside the DLPn
    for(int k=me;k<nb;k+=w) for(int s=0;s<M;++s) {
        T *c=coef+size_t(k)*K*M+s;
        const auto f=[&](int h) { return k<nh ? T(F[(size_t(h)*nh+k)*M+s]):T(0); };
        if constexpr(sto) {
            c[0]=pot ? T(P[size_t(k)*M+s]):f(0);
            for(int h=1;h<4;++h) c[h*M]=f(h);
        } else if constexpr(slp) c[0]=scale*P[size_t(k)*M+s];
        else if constexpr(dlp) c[0]=scale*f(0);
        else if constexpr(slpn) for(int h=0;h<3;++h) c[h*M]=turn(f(1),f(2),f(3),h);
        else {
            const auto g=[&](int a) { return k<(nmax-1)*(nmax-1) ? T(P[(size_t(a)*nh+k)*M+s]):T(0); };
            for(int h=0;h<3;++h) c[h*M]=turn(g(0),g(1),g(2),h);
            if constexpr(K==4) c[3*M]=value_scale*f(0);
        }
    }
    team.sync();

    // 3. Edge nodes: the recurrence of the integrals and the numerators of 1/R and r/R^3.
    for(int i=me;i<ng;i+=w) {
        const T *y=p.edge[i],*d=p.deriv[i];
        harmonics(pot ? nmax:nmax-1,tab.steps,y[0],y[1],y[2],b);
        for(int n=0;n<=N;++n) rotate_degree(n,d,b+n*n,bw+n*n);
        edge_table(N,d,b,bw,tables+i*nm);
        for(int s=0;s<M;++s) {
            T *c=coef+size_t(nb+i)*K*M+s,f[4]={0,0,0,0};
            for(int h=pot && !sto ? 1:0;h<4;++h)
                if constexpr(pot && !sto) for(int k=0;k<nhmax;++k) f[h]+=b[k]*P[(size_t(h)*nhmax+k)*M+s];
                else for(int k=0;k<nh;++k) f[h]+=b[k]*F[(size_t(h)*nh+k)*M+s];
            const T v[3]={-(d[0]*f[0]+d[1]*f[3]-d[2]*f[2]),-(d[1]*f[0]+d[2]*f[1]-d[0]*f[3]),-(d[2]*f[0]+d[0]*f[2]-d[1]*f[1])};
            const T flux=d[0]*f[1]+d[1]*f[2]+d[2]*f[3];
            if constexpr(sto) {
                c[0]=flux;
                if constexpr(pot) {
                    T g[3]={0,0,0};
                    for(int h=0;h<3;++h) for(int k=0;k<nhmax;++k) g[h]+=b[k]*P[(size_t(h+1)*nhmax+k)*M+s];
                    c[0]=d[0]*g[0]+d[1]*g[1]+d[2]*g[2];
                }
                for(int h=0;h<3;++h) c[(h+1)*M]=v[h];
            } else if constexpr(K==1) c[0]=scale*flux;
            else if constexpr(slpn) for(int h=0;h<3;++h) c[h*M]=turn(v[0],v[1],v[2],h);
            else {
                T g[3]={0,0,0};
                for(int a=0;a<3;++a) for(int k=0;k<(nmax-1)*(nmax-1);++k) g[a]+=b[k]*P[(size_t(a)*nh+k)*M+s];
                for(int h=0;h<3;++h) c[h*M]=turn(d[2]*g[1]-d[1]*g[2],d[0]*g[2]-d[2]*g[0],d[1]*g[0]-d[0]*g[1],h);
                // r x (d F0) + r (d.f) by the three components of r
                const T h0=d[0]*f[0],h1=d[1]*f[0],h2=d[2]*f[0];
                T *o=coef+size_t(nb+ng+3*i)*K*M+s;
                for(int h=0;h<3;++h) {
                    o[h*M]=turn(flux,-h2,h1,h);
                    o[(K+h)*M]=turn(h2,flux,-h0,h);
                    o[(2*K+h)*M]=turn(-h1,h0,flux,h);
                }
                if constexpr(K==4) { c[3*M]=value_scale*flux; for(int h=0;h<3;++h) o[(h*K+3)*M]=0; }
            }
        }
        // The terms of degree zero in the target go to the weights of 1/R.
        for(int h=0;h<K*M;++h) {
            T sum=0;
            for(int n=1;n<=N;++n) {
                T part=0;
                for(int k=n*n;k<(n+1)*(n+1);++k) part+=bw[k]*coef[size_t(k)*K*M+h];
                sum+=part/T(n);
            }
            coef[size_t(nb+i)*K*M+h]+=sum;
        }
    }
    team.sync();
    return 0;
}

// out(integrals) for the target x: the integrals I[B_k](x), k<(N+1)^2, from the solid angle by
// the recurrence of edge_table, then the weights w1 of 1/R and for the DLPn line(24,3) of r/R^3.
template<class T,Layer layer> __device__ inline void target_integrals(const T *tables,const T *x,const T *w1,const T (*line)[ng],T omega,T *out)
{
    constexpr int N=degree(layer),nb=(N+1)*(N+1),nm=moments(layer);
    T moment[nm];
    for(int m=0;m<nm;++m) moment[m]=0;
    for(int i=0;i<ng;++i) {
        const T w=w1[i],*z=tables+i*nm;
        for(int m=0;m<nm;++m) moment[m]+=w*z[m];
        out[nb+i]=w;
    }
    const T *u=moment;
    out[0]=omega;
    for(int l=1;l<=N;++l) {
        const T f=T(1)/T(l),t0=f*x[0],tr=T(-.5)*f*x[1],ti=T(-.5)*f*x[2];
        const T *r=out+(l-1)*(l-1);
        T *o=out+l*l,ar[nmax+2],ai[nmax+2],pr[nmax+2],pi_[nmax+2],qr[nmax+2],qi[nmax+2];
        ar[0]=pr[0]=r[0]+u[0];
        pi_[0]=u[1];
        for(int s=1;s<=l;++s) {
            ar[s]=u[4*s-2]; ai[s]=u[4*s-1];
            if(s==l) { qr[s]=2*ar[s]; qi[s]=2*ai[s]; break; }
            const T br=u[4*s],bi=u[4*s+1];
            ar[s]+=r[2*s-1]; ai[s]+=r[2*s];
            pr[s]=ar[s]+br; pi_[s]=ai[s]+bi;
            qr[s]=ar[s]-br; qi[s]=ai[s]-bi;
        }
        o[0]=t0*ar[0]-2*(qr[1]*tr+qi[1]*ti);
        for(int s=1;s<=l;++s) {
            T c=t0*ar[s]+(pr[s-1]*tr-pi_[s-1]*ti),d=t0*ai[s]+(pr[s-1]*ti+pi_[s-1]*tr);
            if(s<l) { c-=qr[s+1]*tr+qi[s+1]*ti; d+=qr[s+1]*ti-qi[s+1]*tr; }
            o[2*s-1]=c;
            o[2*s]=d;
        }
        u+=4*l;
    }
    if constexpr(gradient(layer)) for(int i=0;i<ng;++i) for(int c=0;c<3;++c) out[nb+ng+3*i+c]=line[c][i];
}

// h(rows,M) at a target from its integrals
template<class T,Layer layer,int M> __device__ inline void fields(const T *coef,const T *left,T (*h)[M])
{
    constexpr int K=rows(layer);
    for(int k=0;k<K;++k) for(int s=0;s<M;++s) h[k][s]=0;
    for(int i=0;i<integrals(layer);++i) {
        const T v=left[i],*c=coef+size_t(i)*K*M;
        for(int k=0;k<K;++k) for(int s=0;s<M;++s) h[k][s]+=v*c[k*M+s];
    }
}
// h(rows,36) for the values of any density at the VR8 nodes, from the fits of the 36 modes
template<class T,Layer layer> __device__ inline void nodal_rows(const Tables<T>& tab,const T *coef,const T *left,T (*h)[nv])
{
    constexpr int K=rows(layer);
    T mode[K][nv];
    fields<T,layer,nv>(coef,left,mode);
    for(int j=0;j<nv;++j) for(int k=0;k<K;++k) {
        T sum=0;
        for(int s=0;s<nv;++s) sum+=mode[k][s]*tab.koorn_u[j][s];
        h[k][j]=sum;
    }
}
}
