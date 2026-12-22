/* Right-preconditioned GMRES for VR16 DLP and SLPn. Matrices in Fortran
 * column-major order appear as [column][row]. Only scratch is thread-local. */
#include <math.h>
#include <string.h>
#ifdef QUATAPPROX16_APPLE_ARM64
#include <arm_neon.h>
#include "apple_arm64/qa16_arm.h"
typedef float64x2_t v2;
#elif defined(__linux__) && defined(__x86_64__)
#define QUATAPPROX16_LINUX_X86 1
#include <immintrin.h>
#pragma GCC target("avx2,fma")
typedef __m256d v4;
#endif

enum { p=16, n=136, m=544, restart=40, tile=8, nt=n/tile, lanes=tile/2 };
typedef double vec[4][n];
typedef double coeff[n][p];

/* Upper triangular affine action within each degree of the planar traces.
 * Recur from the preceding degree using the solid-harmonic x,y relations. */
static void transform(double a,double b,double c,coeff R){
    R[0][0]=1.;
    for(int l=2;l<=p;l++){
        int o=l*(l-1)/2,prev=o-l+1;
        double g=sqrt(2.*l*(2*l-1))*.5;
        for(int i=1;i<l;i++)
            for(int j=1;j<=i;j++)
                R[o+i-1][j-1]=a*sqrt((double)(l*l-j*j)/(l*l-i*i))*R[prev+i-1][j-1];
        const double *v=R[o-1];
        for(int j=1;j<=l;j++){
            double t=0.;
            if(j<l)t-=b*(sqrt((double)l*l-j*j)/g)*v[j-1];
            if(j>1)t+=c*(sqrt((double)(l+j)*(l+j-1))*.5/g)*v[j-2];
            if(j<l-1)t+=(sqrt(.5)/g)*R[o+l-3][j-1]-c*(sqrt((double)(l-j)*(l-j-1))*.5/g)*v[j];
            R[o+l-1][j-1]=t;
        }
    }
}

/* Apply a real matrix to four components simultaneously. */
static inline void multiply4(const double mat[n][n],const vec f,vec out){
#ifdef QUATAPPROX16_APPLE_ARM64
    for(int t=0;t<nt;++t){
        v2 a[4][lanes]={0};
        for(int j=0;j<n;++j){
            double c0=f[0][j],c1=f[1][j],c2=f[2][j],c3=f[3][j];
            #pragma clang loop unroll(full)
            for(int k=0;k<lanes;k++){
                v2 v=vld1q_f64(mat[j]+tile*t+k*2);
                a[0][k]=vfmaq_n_f64(a[0][k],v,c0);
                a[1][k]=vfmaq_n_f64(a[1][k],v,c1);
                a[2][k]=vfmaq_n_f64(a[2][k],v,c2);
                a[3][k]=vfmaq_n_f64(a[3][k],v,c3);
            }
        }
        for(int h=0;h<4;h++) for(int k=0;k<lanes;k++)vst1q_f64(out[h]+tile*t+2*k,a[h][k]);
    }
#elif defined(QUATAPPROX16_LINUX_X86)
    /* Twelve rows by four components fill twelve YMM accumulators.
     * The last four rows of the 136-node rule fit one vector each. */
    for(int i=0;i+12<=n;i+=12){
        v4 sum[4][3]={0};
        for(int j=0;j<n;j++){
            v4 u[3];
            for(int k=0;k<3;k++)u[k]=_mm256_loadu_pd(mat[j]+i+4*k);
            for(int h=0;h<4;h++){
                v4 b=_mm256_set1_pd(f[h][j]);
                for(int k=0;k<3;k++)sum[h][k]=_mm256_fmadd_pd(u[k],b,sum[h][k]);
            }
        }
        for(int h=0;h<4;h++)
            for(int k=0;k<3;k++)_mm256_storeu_pd(out[h]+i+4*k,sum[h][k]);
    }
    v4 tail[4]={0};
    for(int j=0;j<n;j++){
        v4 u=_mm256_loadu_pd(mat[j]+n-4);
        for(int h=0;h<4;h++)tail[h]=_mm256_fmadd_pd(u,_mm256_set1_pd(f[h][j]),tail[h]);
    }
    for(int h=0;h<4;h++)_mm256_storeu_pd(out[h]+n-4,tail[h]);
#else
    memset(out,0,sizeof(vec));
    for(int j=0;j<n;j++)
        for(int h=0;h<4;h++)
            for(int i=0;i<n;i++)out[h][i]+=mat[j][i]*f[h][j];
#endif
}

/* P = R(A^-1) Z_ref^-1 (-k) (I - omega K2)^ncorr.
 * K2 f = dx f_x + dy f_y + dz (j f_x - i f_y). */
static void apply(const vec f,vec out,const coeff R,const double ref[n][n],
                  const double dxi[n][n],const double deta[n][n],const double ai[2][2],
                  const double delta[n][3],double omega,int ncorr){
    vec q,u,v,tmp;
    memcpy(tmp,f,sizeof(tmp));
    for(int pass=0;pass<ncorr;pass++){
        multiply4(dxi,tmp,u);
        multiply4(deta,tmp,v);
        for(int i=0;i<n;i++){
            double x[4],y[4],a[4];
            for(int h=0;h<4;h++){
                x[h]=ai[0][0]*u[h][i];
                y[h]=ai[1][0]*u[h][i]+ai[1][1]*v[h][i];
                a[h]=delta[i][0]*x[h]+delta[i][1]*y[h];
            }
            double z=delta[i][2];
            tmp[0][i]-=omega*(a[0]+z*(y[1]-x[2]));
            tmp[1][i]-=omega*(a[1]+z*(x[3]-y[0]));
            tmp[2][i]-=omega*(a[2]+z*(x[0]+y[3]));
            tmp[3][i]-=omega*(a[3]-z*(x[1]+y[2]));
        }
    }
    multiply4(ref,tmp,q);
    for(int l=1;l<=p;l++){
        int o=l*(l-1)/2;
        for(int i=0;i<l;i++){
            double w=0,x=0,y=0,z=0;
            for(int j=0;j<=i;j++){
                double v=R[o+i][j];
                w=fma(v,q[0][o+j],w);
                x=fma(v,q[1][o+j],x);
                y=fma(v,q[2][o+j],y);
                z=fma(v,q[3][o+j],z);
            }
            out[0][o+i]=z; out[1][o+i]=y; out[2][o+i]=-x; out[3][o+i]=-w;
        }
    }
}

#if defined(QUATAPPROX16_APPLE_ARM64) || defined(QUATAPPROX16_LINUX_X86)
#ifdef QUATAPPROX16_LINUX_X86
_Alignas(64)
#endif
static _Thread_local double xyzt[nt][n][3][tile];
static void pack(const double md[m][m]){
    for(int j=0;j<n;j++)
        for(int t=0;t<nt;t++)
            for(int k=0;k<3;k++)
                memcpy(xyzt[t][j][k],md[j]+(k+1)*n+t*tile,tile*sizeof(double));
}
#endif

#ifdef QUATAPPROX16_APPLE_ARM64
/* f-Q*a, one tile of nodes and all four components in registers.
   A null density gives -Q*a. */
static void residual(const double *f,const vec a, vec r){
    for(int t=0;t<nt;t++){
        v2 w[lanes]={0},x[lanes]={0},y[lanes]={0},z[lanes]={0};
        if(f)for(int k=0;k<lanes;k++)w[k]=vld1q_f64(f+tile*t+2*k);
        for(int j=0;j<n;j++){
            double b0=a[0][j],b1=a[1][j],b2=a[2][j],b3=a[3][j];
            #pragma clang loop unroll(full)
            for(int k=0;k<lanes;k++){
                v2 u=vld1q_f64(xyzt[t][j][0]+2*k);
                v2 v=vld1q_f64(xyzt[t][j][1]+2*k);
                v2 s=vld1q_f64(xyzt[t][j][2]+2*k);
                w[k]=vfmaq_n_f64(w[k],u,b1); x[k]=vfmsq_n_f64(x[k],u,b0);
                y[k]=vfmaq_n_f64(y[k],u,b3); z[k]=vfmsq_n_f64(z[k],u,b2);
                w[k]=vfmaq_n_f64(w[k],v,b2); x[k]=vfmsq_n_f64(x[k],v,b3);
                y[k]=vfmsq_n_f64(y[k],v,b0); z[k]=vfmaq_n_f64(z[k],v,b1);
                w[k]=vfmaq_n_f64(w[k],s,b3); x[k]=vfmaq_n_f64(x[k],s,b2);
                y[k]=vfmsq_n_f64(y[k],s,b1); z[k]=vfmsq_n_f64(z[k],s,b0);
            }
        }
        for(int k=0;k<lanes;k++){
            vst1q_f64(r[0]+tile*t+2*k,w[k]); vst1q_f64(r[1]+tile*t+2*k,x[k]);
            vst1q_f64(r[2]+tile*t+2*k,y[k]); vst1q_f64(r[3]+tile*t+2*k,z[k]);
        }
    }
}

/* Same TwoSum and product error as qa16_arm_compensated_residual.
 * Moving a block sign onto the coefficient leaves both products unchanged. */
static inline void compensated(v2 *h,v2 *lo,v2 M,double x){
    v2 term=vmulq_n_f64(M,-x);
    v2 sum=vaddq_f64(*h,term);
    v2 t=vsubq_f64(sum,*h);
    v2 terr=vaddq_f64(vsubq_f64(*h,vsubq_f64(sum,t)),vsubq_f64(term,t));
    v2 rnd=vfmaq_n_f64(term,M,x);
    *lo=vaddq_f64(*lo,vsubq_f64(terr,rnd));
    *h=sum;
}

#endif

/* Recompute f-MD*x with product and summation error compensation. */
static void audit(const double md[m][m],const double *f,int components,const vec x,vec r){
#if defined(QUATAPPROX16_APPLE_ARM64) || defined(QUATAPPROX16_LINUX_X86)
    /* The VR16 harmonic-gradient matrix represents a pure quaternion.
     * Each row lists signed, one-based indices of the three blocks in
     * xyzt. Visit column blocks and then columns in the original order.
     * pack(md) has already run for this solve, including the zero-step case. */
    (void)md;
    static const int element[4][4]={
        { 0,-1,-2,-3}, { 1, 0,-3, 2}, { 2, 3, 0,-1}, { 3,-2, 1, 0}
    };
#endif
#ifdef QUATAPPROX16_APPLE_ARM64
    for(int t=0;t<nt;t++) for(int row=0;row<4;row++){
        v2 h[lanes]={0},lo[lanes]={0};
        if(row<components)
            for(int k=0;k<lanes;k++)h[k]=vld1q_f64(f+row*n+tile*t+2*k);
        for(int col=0;col<4;col++){
            int idx=element[row][col];
            if(!idx)continue;
            int k0=idx<0?-idx-1:idx-1;
            for(int j=0;j<n;j++){
                double v=idx<0?-x[col][j]:x[col][j];
                #pragma clang loop unroll(full)
                for(int k=0;k<lanes;k++)
                    compensated(h+k,lo+k,vld1q_f64(xyzt[t][j][k0]+2*k),v);
            }
        }
        for(int k=0;k<lanes;k++)vst1q_f64(r[row]+tile*t+2*k,h[k]+lo[k]);
    }
#elif defined(QUATAPPROX16_LINUX_X86)
    /* Preserve column order and both rounding corrections in each lane. */
    for(int t=0;t<nt;t++) for(int row=0;row<4;row++){
        v4 hi[2]={0},lo[2]={0};
        if(row<components)
            for(int k=0;k<2;k++)hi[k]=_mm256_loadu_pd(f+row*n+t*tile+4*k);
        for(int col=0;col<4;col++){
            int idx=element[row][col];
            if(!idx)continue;
            int block=idx<0?-idx-1:idx-1;
            for(int j=0;j<n;j++){
                v4 b=_mm256_set1_pd(idx<0?x[col][j]:-x[col][j]);
                for(int k=0;k<2;k++){
                    v4 a=_mm256_loadu_pd(xyzt[t][j][block]+4*k);
                    v4 term=a*b,sum=hi[k]+term,part=sum-hi[k];
                    v4 err=(hi[k]-(sum-part))+(term-part);
                    lo[k]+=err+_mm256_fmsub_pd(a,b,term);
                    hi[k]=sum;
                }
            }
        }
        for(int k=0;k<2;k++)_mm256_storeu_pd(r[row]+t*tile+4*k,hi[k]+lo[k]);
    }
#else
    for(int i=0;i<m;i++){
        double hi=i<components*n?f[i]:0.,lo=0.;
        for(int j=0;j<m;j++){
            double b=x[j/n][j%n],a=-md[j][i],v=a*b;
            double w=hi+v,t=w-hi;
            lo+=((hi-(w-t))+(v-t))+fma(a,b,-v);
            hi=w;
        }
        r[i/n][i%n]=hi+lo;
    }
#endif
}

static inline void product(const double md[m][m],const vec x,vec out){
#ifdef QUATAPPROX16_APPLE_ARM64
    (void)md;
    residual(NULL,x,out);
    for(int h=0;h<4;h++)for(int i=0;i<n;i++)out[h][i]=-out[h][i];
#elif defined(QUATAPPROX16_LINUX_X86)
    /* Form Q*x from the three gradient blocks, eight nodes per tile. */
    (void)md;
    for(int t=0;t<nt;t++){
        v4 w[2]={0},a[2]={0},b[2]={0},c[2]={0};
        for(int j=0;j<n;j++){
            v4 q0=_mm256_set1_pd(x[0][j]),q1=_mm256_set1_pd(x[1][j]);
            v4 q2=_mm256_set1_pd(x[2][j]),q3=_mm256_set1_pd(x[3][j]);
            for(int k=0;k<2;k++){
                v4 u=_mm256_loadu_pd(xyzt[t][j][0]+4*k);
                v4 v=_mm256_loadu_pd(xyzt[t][j][1]+4*k);
                v4 s=_mm256_loadu_pd(xyzt[t][j][2]+4*k);
                w[k]=_mm256_fnmadd_pd(u,q1,w[k]); a[k]=_mm256_fmadd_pd(u,q0,a[k]);
                b[k]=_mm256_fnmadd_pd(u,q3,b[k]); c[k]=_mm256_fmadd_pd(u,q2,c[k]);
                w[k]=_mm256_fnmadd_pd(v,q2,w[k]); a[k]=_mm256_fmadd_pd(v,q3,a[k]);
                b[k]=_mm256_fmadd_pd(v,q0,b[k]); c[k]=_mm256_fnmadd_pd(v,q1,c[k]);
                w[k]=_mm256_fnmadd_pd(s,q3,w[k]); a[k]=_mm256_fnmadd_pd(s,q2,a[k]);
                b[k]=_mm256_fmadd_pd(s,q1,b[k]); c[k]=_mm256_fmadd_pd(s,q0,c[k]);
            }
        }
        for(int k=0;k<2;k++){
            int i=t*tile+4*k;
            _mm256_storeu_pd(out[0]+i,w[k]); _mm256_storeu_pd(out[1]+i,a[k]);
            _mm256_storeu_pd(out[2]+i,b[k]); _mm256_storeu_pd(out[3]+i,c[k]);
        }
    }
#else
    memset(out,0,sizeof(vec));
    for(int j=0;j<m;j++)
        for(int h=0;h<4;h++)
            for(int i=0;i<n;i++)out[h][i]+=md[j][h*n+i]*x[j/n][j%n];
#endif
}

static inline double dot(const double *x,const double *y,int count){
#ifdef QUATAPPROX16_APPLE_ARM64
    v2 a={0},b={0},c={0},d={0};
    int i=0;
    for(;i+8<=count;i+=8){
        a=vfmaq_f64(a,vld1q_f64(x+i),vld1q_f64(y+i));
        b=vfmaq_f64(b,vld1q_f64(x+i+2),vld1q_f64(y+i+2));
        c=vfmaq_f64(c,vld1q_f64(x+i+4),vld1q_f64(y+i+4));
        d=vfmaq_f64(d,vld1q_f64(x+i+6),vld1q_f64(y+i+6));
    }
    for(;i+2<=count;i+=2)a=vfmaq_f64(a,vld1q_f64(x+i),vld1q_f64(y+i));
    return vaddvq_f64(a+b+c+d);
#elif defined(QUATAPPROX16_LINUX_X86)
    /* Both possible lengths, n and 4*n, are multiples of eight. */
    v4 a={0},b={0};
    for(int i=0;i<count;i+=8){
        a=_mm256_fmadd_pd(_mm256_loadu_pd(x+i),_mm256_loadu_pd(y+i),a);
        b=_mm256_fmadd_pd(_mm256_loadu_pd(x+i+4),_mm256_loadu_pd(y+i+4),b);
    }
    v4 s=a+b;
    return (s[0]+s[2])+(s[1]+s[3]);
#else
    double sum=0.;
    for(int i=0;i<count;i++)sum+=x[i]*y[i];
    return sum;
#endif
}

static inline double inner(const vec x,const vec y){
    double sum=0.;
    for(int h=0;h<4;h++)sum+=dot(x[h],y[h],n);
    return sum;
}
static inline double norm2(const vec x){return sqrt(inner(x,x));}
static inline void add(vec x,double omega,const vec y){
    for(int h=0;h<4;h++) for(int j=0;j<n;j++)
        x[h][j]=fma(omega,y[h][j],x[h][j]);
}
static void scale_from(vec y,const vec x,double t){
    for(int h=0;h<4;h++)for(int j=0;j<n;j++)y[h][j]=x[h][j]*t;
}

/* DLP supplies just the scalar block. SLPn supplies all four blocks in
 * Fortran density(n,4) order. Both use the same quaternion Krylov space. */
static inline void solve_quadratic(const double md[m][m],const double *f,int components,double out[n][4],
        const double ref[n][n],const double dxi[n][n],const double deta[n][n],
        const double ai[2][2],const double delta[n][3],const double *omega,const int *ncorr,
        const double *tol,const int *maxiter,int *niter,double *relres,int *info){
    static _Thread_local vec v[restart+1],z[restart];
    double H[restart][restart],cs[restart],sn[restart],y[restart];
    coeff R;
    vec a,r={0};
    *info=-1; *niter=0; *relres=INFINITY;
    memset(out,0,sizeof(vec));
    if(*maxiter<0 || *ncorr<0 || *ncorr>2 || !isfinite(*omega) ||
       !(*tol>0.) || !isfinite(*tol) || ai[0][1]!=0. ||
       !(ai[0][0]>0.) || !(ai[1][1]>0.))return;
    const int count=components*n;
    const double fn=sqrt(dot(f,f,count)),limit=*tol*fn;
    if(!isfinite(fn))return;
    if(fn==0.){
        for(int i=0;i<count;i++)if(f[i]!=0.)return;
        *info=0; *relres=0.; return;
    }
    transform(ai[0][0],ai[1][0],ai[1][1],R);
#if defined(QUATAPPROX16_APPLE_ARM64) || defined(QUATAPPROX16_LINUX_X86)
    pack(md);
#endif
    /* Remove the constant at the first node, then restore its exact
     * coefficient sqrt(2) * k * f(0) after preconditioning. */
    for(int h=0;h<components;h++)
        for(int i=0;i<n;i++)r[h][i]=f[h*n+i]-f[h*n];
    apply(r,a,R,ref,dxi,deta,ai,delta,*omega,*ncorr);
    if(components==4){
        a[0][0]-=sqrt(2.)*f[3*n];
        a[1][0]-=sqrt(2.)*f[2*n];
        a[2][0]+=sqrt(2.)*f[n];
    }
    a[3][0]+=sqrt(2.)*f[0];
    product(md,a,r);
    for(int h=0;h<4;h++)
        for(int i=0;i<n;i++)r[h][i]=(h<components?f[h*n+i]:0.)-r[h][i];

    int steps=0;
    for(;;){
        double beta=norm2(r);
        /* Audit at each tentative stop. Reuse the true residual to restart. */
        if(steps || beta<=limit || !isfinite(beta) || steps>=*maxiter){
            audit(md,f,components,a,r);
            beta=norm2(r);
            *relres=beta/fn;
            if(!isfinite(*relres)){*info=2;break;}
            if(*relres<=*tol){*info=0;break;}
            if(steps>=*maxiter){*info=1;break;}
        }
        scale_from(v[0],r,1./beta);
        double g[restart+1]={0};
        g[0]=beta;
        int k=0;
        for(int j=0;j<restart && steps<*maxiter;j++){
            ++steps;
            k=j+1;
            apply(v[j],z[j],R,ref,dxi,deta,ai,delta,*omega,*ncorr);
            product(md,z[j],r);
            // Two-pass modified Gram-Schmidt. H is stored by columns.
            for(int i=0;i<=j;i++)H[j][i]=0.;
            for(int pass=0;pass<2;pass++)for(int i=0;i<=j;i++){
                double d=inner(v[i],r);
                H[j][i]+=d;
                add(r,-d,v[i]);
            }
            double h=norm2(r);
            for(int i=0;i<j;i++){
                double u=H[j][i],w=H[j][i+1];
                H[j][i]=cs[i]*u+sn[i]*w;
                H[j][i+1]=-sn[i]*u+cs[i]*w;
            }
            double d=hypot(H[j][j],h);
            if(!(d>0) || !isfinite(d)){
                audit(md,f,components,a,r);
                *relres=norm2(r)/fn;
                *info=(*relres<=*tol)?0:2;
                goto done;
            }
            cs[j]=H[j][j]/d; sn[j]=h/d;
            H[j][j]=d;
            g[j+1]=-sn[j]*g[j]; g[j]*=cs[j];
            if(fabs(g[j+1])<=limit*0.84 || h==0.)break;
            scale_from(v[j+1],r,1./h);
        }
        for(int i=k-1;i>=0;i--){
            double b=g[i];
            for(int j=i+1;j<k;j++)b-=H[j][i]*y[j];
            y[i]=b/H[i][i];
        }
        for(int j=0;j<k;j++)add(a,y[j],z[j]);
    }
done:
    *niter=steps;
    for(int j=0;j<n;j++)for(int h=0;h<4;h++)out[j][h]=a[h][j];
}

void qa16_quaternion_gmres_quadratic(const double md[m][m],const double *f,double out[n][4],
        const double ref[n][n],const double dxi[n][n],const double deta[n][n],
        const double ai[2][2],const double delta[n][3],const double *omega,const int *ncorr,
        const double *tol,const int *maxiter,int *niter,double *relres,int *info){
    solve_quadratic(md,f,1,out,ref,dxi,deta,ai,delta,omega,ncorr,tol,maxiter,niter,relres,info);
}

void qa16_quaternion_gmres_quadratic_slpn(const double md[m][m],const double *f,double out[n][4],
        const double ref[n][n],const double dxi[n][n],const double deta[n][n],
        const double ai[2][2],const double delta[n][3],const double *omega,const int *ncorr,
        const double *tol,const int *maxiter,int *niter,double *relres,int *info){
    solve_quadratic(md,f,4,out,ref,dxi,deta,ai,delta,omega,ncorr,tol,maxiter,niter,relres,info);
}
