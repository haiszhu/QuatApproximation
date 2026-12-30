// Order 4: the edge integrals of a near target, for device code. The CPU has them in orders/vr4.f90.
#pragma once
#include "fit_vr4.cuh"

namespace qa4 {
// l(p)(i,j) is what the plane Laplacian of x^i y^j takes from the row p of all plane monomials.
template<class T> __device__ inline void laplacian(const T *p,T *l)
{
#pragma unroll
    for(int k=0;k<=4;++k)
#pragma unroll
        for(int j=0;j<=k;++j) {
            const int i=k-j;
            T s=0;
            if(i>1) s+=T(i*(i-1))*p[even(i-2,j)];
            if(j>1) s+=T(j*(j-1))*p[even(i,j-2)];
            l[even(i,j)]=s;
        }
}
// The integrals of the harmonic polynomials at the target x: those about x from the edges, by the degree of each, and then shifted
template<class T> __device__ inline void harmonic_rows(V3<T> x,const double (*node)[3],const double (*slope)[3],const T (*w1)[4],T omega,T *row)
{
    T h[nb],p[15],o[15],l[15],l2[15],lo[15];
    for(int b=0;b<nb;++b) row[b]=0;
    for(int i=0;i<ne;++i) {
        const V3<T> r=load<T>(node[i])-x;
        harmonic_basis<false>(r,h);
        harmonic_slopes(h,w1[i/4][i%4]*cross(load<T>(slope[i]),r),[&](int b,T s,int) { row[b]+=s; });
    }
#pragma unroll
    for(int k=1;k<=4;++k)
#pragma unroll
        for(int j=0;j<=k;++j) {
            row[even(k-j,j)]*=T(1./k);
            if(j<k) row[odd(k-1-j,j)]*=T(1./k);
        }
    row[0]=-omega;
    for(int b=0;b<15;++b) { p[b]=row[b]; o[b]=b<10 ? row[15+b]:T(0); }
    laplacian(p,l); laplacian(l,l2); laplacian(o,lo);
    const T z=x.z,z2=z*z/2,z3=z*z2/3;
    for(int b=0;b<15;++b) row[b]=p[b]-z2*l[b]+z*z3/4*l2[b]-z*lo[b];
    for(int b=0;b<10;++b) row[15+b]=o[b]-z2*lo[b]+z*p[b]-z3*l[b];
    laplacian(lo,l2);
    for(int b=0;b<15;++b) row[b]+=z3*l2[b];
    // In x and y by Horner's rule run backward
#pragma unroll
    for(int f=0;f<2;++f) {
        T *q=row+15*f;
#pragma unroll
        for(int j=0;j<4-f;++j)
#pragma unroll
            for(int a=3-f-j;a>=0;--a)
#pragma unroll
                for(int i=a;i<4-f-j;++i) q[even(i+1,j)]+=x.x*q[even(i,j)];
#pragma unroll
        for(int i=0;i<4-f;++i)
#pragma unroll
            for(int a=3-f-i;a>=0;--a)
#pragma unroll
                for(int j=a;j<4-f-i;++j) q[even(i,j+1)]+=x.y*q[even(i,j)];
    }
}

// The numerators of 1/R^3 and 1/R^5 on an edge, for line4::line_integral: r and tau = dr/dt, c = r x tau, a is the target's normal, v are
// the edge values of right_sides. The Laplace kernels take them for each of the four cubics.
template<int kernel,class T> struct Line {
    static constexpr int size=lp8::stokes(kernel) ? 1:4;
    const T *v;                                        // from the edge's first node
    V3<T> a,sum[size];

    template<class S> __device__ S value(int f,const S *l) const { return v[f*ne]*l[0]+v[f*ne+1]*l[1]+v[f*ne+2]*l[2]+v[f*ne+3]*l[3]; }
    template<class S> __device__ V3<S> third(const S *l,V3<S> r,V3<S> tau) const
    {
        const V3<S> c=cross(r,tau);
        if constexpr(kernel==RRQ8_STO_DLP) return T(-1)*(dot(r,V3<S>{value(0,l),value(1,l),value(2,l)})*c);
        const S ar=dot(a,r);
        const V3<S> traction=ar*(value(kernel==RRQ8_STO_SLPN ? 0:3,l)*r-value(kernel==RRQ8_STO_SLPN ? 1:4,l)*c);
        if constexpr(kernel==RRQ8_STO_SLPN) return T(-1)*traction;
        const V3<S> f{value(0,l),value(1,l),value(2,l)},q=cross(tau,f);
        return ar*q+dot(a,q)*r-dot(a,c)*f-dot(a,f)*c-T(2)*traction;
    }
    __device__ void node(const T *l,V3<T> r,V3<T> tau,T w3,T w5)
    {
        if constexpr(size==4) {
            const V3<T> c=w3*cross(r,tau);
            for(int i=0;i<4;++i) sum[i]=sum[i]-l[i]*c;
        } else sum[0]=sum[0]+w3*third(l,r,tau);
        if constexpr(kernel==RRQ8_STO_DLPN) sum[0]=sum[0]-(6*w5*dot(a,r)*dot(r,cross(tau,V3<T>{value(0,l),value(1,l),value(2,l)})))*r;
    }
    __device__ void root(const Complex<T> *l,const Complex<T> *dl,V3<Complex<T>> r,V3<Complex<T>> tau,V3<Complex<T>> curve,Complex<T> k3,
        Complex<T> k50,Complex<T> k51)
    {
        const auto im=[](V3<Complex<T>> b) { return V3<T>{b.x.im,b.y.im,b.z.im}; };
        if constexpr(size==4) {
            const V3<Complex<T>> c=k3*cross(r,tau);
            for(int i=0;i<4;++i) sum[i]=sum[i]-im(l[i]*c);
        } else sum[0]=sum[0]+im(k3*third(l,r,tau));
        if constexpr(kernel==RRQ8_STO_DLPN) {
            const V3<Complex<T>> f{value(0,l),value(1,l),value(2,l)},df{value(0,dl),value(1,dl),value(2,dl)},q=cross(tau,f);
            const Complex<T> ar=dot(a,r),rq=dot(r,q);  // and r'.q = 0
            const V3<Complex<T>> slope=(dot(a,tau)*rq+ar*dot(r,cross(curve,f)+cross(tau,df)))*r+(ar*rq)*tau;
            sum[0]=sum[0]-T(6)*im((k50*ar*rq)*r+k51*slope);
        }
    }
};

// A kernel's results at the target tx from the patch's fit: result_size numbers
template<int kernel,class T,class G> __device__ inline void translate(const line4::Tables<T>& t,const G& p,const T *fit,const double *tx,
    const double *tnx,const line4::Weights<T>& e,T omega,T *u)
{
    constexpr int K=rows(kernel),Q=terms(kernel),length=row_length(kernel),out=lp8::outputs(kernel);
    double local[3];
    rrq8::to_local(p,tx,local);
    const V3<T> x=load<T>(local);
    T value[K][lp8::stokes(kernel) ? 1:Q];
    if constexpr(quaternion(kernel)) for(int o=0;o<out;++o,fit+=quaternion_size) {
        // (l(x) omega + the sum over the edges of int G/R dt with G's twelve terms in x), l = l0+x.(l1+(S+E x) x)
        const V3<T> v=load<T>(fit+1)+(Traceless<T>{fit[4],fit[5],fit[6],fit[7],fit[8]}*x+contract(fit+9,x)*x),turn=cross(x,v);
        const T term[12]={1,x.x,x.y,x.z,x.x*x.x-x.z*x.z,x.y*x.y-x.z*x.z,x.x*x.y,x.x*x.z,x.y*x.z,turn.x,turn.y,turn.z};
        T s=(fit[0]+dot(x,v))*omega;
        for(int i=0;i<ne;++i) {
            T g=0;
            for(int k=0;k<12;++k) g+=term[k]*fit[16+12*i+k];
            s+=e.w1[i/4][i%4]*g;
        }
        value[o][0]=s;
    } else {
        T row[nb+ne];
        harmonic_rows(x,p.node,p.slope,e.w1,omega,row);
        for(int i=0;i<ne;++i) row[nb+i]=e.w1[i/4][i%4];
        const auto term=[&](int k) { T s=0; for(int b=0;b<length;++b) s+=fit[k*length+b]*row[b]; return s; };
        const T *v=fit+values_at(kernel);
        V3<T> a{0,0,0};
        if constexpr(lp8::traction(kernel)) a={T(pg8::dot(p.rotation[0],tnx)),T(pg8::dot(p.rotation[1],tnx)),T(pg8::dot(p.rotation[2],tnx))};
        if constexpr(lp8::stokes(kernel)) {
            constexpr bool traction=lp8::traction(kernel);
            const V3<T> b=traction ? a:x;
            const T b0=traction ? (kernel==RRQ8_STO_DLPN ? 2:1)*dot(a,x):T(1);
            for(int o=0;o<K;++o) value[o][0]=b0*term(o*Q)+b.x*term(o*Q+1)+b.y*term(o*Q+2)+b.z*term(o*Q+3);
        } else for(int o=0;o<K;++o) for(int q=0;q<Q;++q) value[o][q]=term(o*Q+q);
        if constexpr(edge_values(kernel)>0) for(int k=0;k<3;++k) {
            Line<kernel,T> line;
            line.v=v+4*k; line.a=a;
            for(auto& s:line.sum) s={0,0,0};
            line4::line_integral(t,p.edge[k],p.orientation,local,e,k,line);
            for(int i=0;i<line.size;++i) {
                const T s[3]={line.sum[i].x,line.sum[i].y,line.sum[i].z};
                for(int o=0;o<3;++o) for(int q=0;q<(lp8::stokes(kernel) ? 1:Q);++q) value[o][q]+=lp8::stokes(kernel) ? s[o]:v[q*ne+4*k+i]*s[o];
            }
        }
    }
    // The powers of the scale, and the global axes
    constexpr double over=quaternion(kernel) ? 1:kernel==RRQ8_STO_SLP ? .5*pg8::inv4pi:pg8::inv4pi;
    constexpr int power=kernel==RRQ8_LAP_SLP || kernel==RRQ8_HELM_SLP || kernel==RRQ8_STO_SLP ? -1:
        kernel==RRQ8_LAP_DLPN || kernel==RRQ8_HELM_DLPN || kernel==RRQ8_STO_DLPN ? 1:0;
    const T factor=T(over*(power<0 ? 1/p.scale:power ? p.scale:1.));
    for(int q=0;q<(lp8::stokes(kernel) ? 1:Q);++q) {
        if constexpr(out==1) u[q]=factor*value[0][q];
        else for(int k=0;k<3;++k)
            u[k*(lp8::helmholtz(kernel) ? nv:1)+q]=factor*(T(p.rotation[0][k])*value[0][q]+T(p.rotation[1][k])*value[1][q]+T(p.rotation[2][k])*value[2][q]);
        if constexpr(K==4) u[3*nv+q]=T(over)*value[3][q];
    }
    if constexpr(lp8::helmholtz(kernel)) for(int k=0;k<3;++k) u[K*nv+k]=T(tx[k]-p.center[k]);
}
}
