! Order 8: the Laplace and Stokes fits and edge integrals. Each is one vector routine in C, fit_vr8.c and edges_vr8.c of
! the platform's folder, with its formulas there. quatapprox.f90 gives them the names that all orders share.

! ======== On a GPU ========

! Steps 4 and 7, where each array is an address on the device: linux_cuda/steps_vr8.cu, in FP64 with the densities in FP32, and
! apple_metal/quatapprox_vr8.m, all in FP32. They return -3 where there is no code yet, as at order 4. The arguments from
! tables on are for Metal only: CUDA has them in frame and rfc. linux_cuda/steps_vr16.cu and
! apple_metal/quatapprox_vr16.m have order 16.
module qa8_gpu_mod
  use iso_c_binding, only: c_int,c_int64_t,c_double,c_double_complex,c_ptr
  implicit none
  interface
    integer(c_int) function qa8_gpu_build_fit_r64(ikernel,nv,npatches,frame,f,fit,tables) bind(C)
      import :: c_int,c_double,c_ptr
      integer(c_int),intent(in) :: ikernel,nv,npatches
      real(c_double),intent(in) :: frame(*),f(*)
      real(c_double),intent(inout) :: fit(*)
      type(c_ptr),value :: tables
    end function
    integer(c_int) function qa8_gpu_translate_edge_integrand_r64(ikernel,nv,npatches,m,local_start,tx,group,frame,fit,rfc,omega, &
        uc,tnx,tables,troot,weff1,weff3) bind(C)
      import :: c_int,c_int64_t,c_double,c_double_complex,c_ptr
      integer(c_int),intent(in) :: ikernel,nv,npatches,group(*)
      integer(c_int64_t),intent(in) :: m,local_start(*),rfc(*)
      real(c_double),intent(in) :: tx(*),frame(*),fit(*),omega(*)
      real(c_double),intent(inout) :: uc(*)
      real(c_double),intent(in),optional :: tnx(*)
      type(c_ptr),value :: tables
      complex(c_double_complex),intent(in) :: troot(*)
      real(c_double),intent(in) :: weff1(*),weff3(*)
    end function
  end interface
end module

! ======== Laplace ========

! FP64 order-8 Laplace layers.
module qa8_lap3d_mod
  use iso_c_binding, only: c_int32_t,c_int64_t,c_double
  implicit none
  private
  public :: qa8_lap3ddlp_fit_order_r64
  public :: qa8_lap3ddlp_build_fit_r64, qa8_lap3dslp_build_fit_r64
  public :: qa8_lap3ddlp_translate_edge_integrand_r64, qa8_lap3dslp_translate_edge_integrand_r64, &
            qa8_lap3dslpn_translate_edge_integrand_r64, qa8_lap3ddlpn_translate_edge_integrand_r64, &
            qa8_lap3ddlpnn_translate_edge_integrand_r64
  public :: qa8_lap3ddlp_edge_translate_r64, qa8_lap3dslp_edge_translate_r64, qa8_lap3dslpn_edge_translate_r64, &
            qa8_lap3ddlpn_edge_translate_r64, qa8_lap3ddlpnn_edge_translate_r64
  public :: qa8_gemm, qa8_paired_gemm

  ! sx, snx and the edge nodes sxbd with tangents dsxbd are in the local frame,
  ! nbd = 3*gl. a holds the four fields of a fit and b the potential of the SLP.
  ! w1 are the weights of 1/R and line those of linepot_lap3ddlpn_edge_weights_r64
  ! or linepot_lap3ddlpnn_edge_weights_r64.
  interface
    ! The column-major product c = a*b of m rows, n columns and k terms.
    subroutine qa8_gemm(m,n,k,a,lda,b,ldb,c,ldc) bind(C)
      import :: c_int32_t,c_double
      integer(c_int32_t),value :: m,n,k,lda,ldb,ldc
      real(c_double),intent(in) :: a(lda,k),b(ldb,n)
      real(c_double),intent(inout) :: c(*)           ! (ldc,n), also from an element of a larger array
      !GCC$ ATTRIBUTES NO_ARG_CHECK :: c
    end subroutine
    ! The VR8 columns c(m,36) of a kernel at the nodes of a level, a its neven even
    ! and then its nodd odd columns, by the maps pe and po of these. pair_a and
    ! pair_b are the pairs of VR8 nodes.
    subroutine qa8_paired_gemm(m,neven,nodd,a,lda,pe,po,ldp,pair_a,pair_b,c,ldc) bind(C)
      import :: c_int32_t,c_double
      integer(c_int32_t),value :: m,neven,nodd,lda,ldp,ldc
      real(c_double),intent(in) :: a(*),pe(ldp,20),po(ldp,16)
      integer(c_int32_t),intent(in) :: pair_a(20),pair_b(20)
      real(c_double),intent(inout) :: c(ldc,36)
    end subroutine
    ! order takes VR8 values to the nodes of the fit. Put its rows in the order
    ! in which the fits eliminate the nodes of patches like sx, and set page 2:
    ! rows 37 to 56 as combinations of rows 1 to 36.
    subroutine qa8_lap3ddlp_fit_order_r64(sx,order) bind(C)
      import :: c_int32_t,c_double
      real(c_double),intent(in) :: sx(3,36)
      real(c_double),intent(inout) :: order(56,36,2)
    end subroutine
    ! The fits of the quaternion densities, nc = 1 or even. The SLP's gives the
    ! potential too, those of the DLPn, DLPnn and SLPn are as the DLP's.
    subroutine qa8_lap3ddlp_build_fit_r64(nc,sx,order,density,a,info) bind(C)
      import :: c_int32_t,c_int64_t,c_double
      integer(c_int64_t),value :: nc
      real(c_double),intent(in) :: sx(3,36),density(*)
      real(c_double),intent(in) :: order(56,36,2)
      real(c_double),intent(inout) :: a(*)
      integer(c_int32_t),intent(out) :: info
      ! density(4,36,nc), a(nc,100,4)
      !GCC$ ATTRIBUTES NO_ARG_CHECK :: density, a
    end subroutine
    subroutine qa8_lap3dslp_build_fit_r64(nc,sx,order,density,a,b,info) bind(C)
      import :: c_int32_t,c_int64_t,c_double
      integer(c_int64_t),value :: nc
      real(c_double),intent(in) :: sx(3,36),density(*)
      real(c_double),intent(in) :: order(56,36,2)
      real(c_double),intent(inout) :: a(*),b(*)
      integer(c_int32_t),intent(out) :: info
      ! density(4,36,nc), a(nc,100,4), b(nc,121,4)
      !GCC$ ATTRIBUTES NO_ARG_CHECK :: density, a, b
    end subroutine
    ! The layers of one density at the targets, in the local frame.
    subroutine qa8_lap3ddlp_translate_edge_integrand_r64(m,tx,nbd,sxbd,dsxbd,a,w1,omega,pot) bind(C)
      import :: c_int64_t,c_double
      integer(c_int64_t),value :: m,nbd
      real(c_double),intent(in) :: tx(3,m),sxbd(3,nbd),dsxbd(3,nbd),a(*),w1(*),omega(m)
      real(c_double),intent(out) :: pot(m)
      ! a(100,4), w1(nbd,m)
      !GCC$ ATTRIBUTES NO_ARG_CHECK :: a, w1
    end subroutine
    subroutine qa8_lap3dslp_translate_edge_integrand_r64(m,tx,nbd,sxbd,dsxbd,a,b,w1,omega,pot) bind(C)
      import :: c_int64_t,c_double
      integer(c_int64_t),value :: m,nbd
      real(c_double),intent(in) :: tx(3,m),sxbd(3,nbd),dsxbd(3,nbd),a(*),b(*),w1(*),omega(m)
      real(c_double),intent(out) :: pot(m)
      ! a(100,4), b(121,4), w1(nbd,m)
      !GCC$ ATTRIBUTES NO_ARG_CHECK :: a, b, w1
    end subroutine
    subroutine qa8_lap3dslpn_translate_edge_integrand_r64(m,tx,nbd,sxbd,dsxbd,a,w1,omega,grad) bind(C)
      import :: c_int64_t,c_double
      integer(c_int64_t),value :: m,nbd
      real(c_double),intent(in) :: tx(3,m),sxbd(3,nbd),dsxbd(3,nbd),a(*),w1(*),omega(m)
      real(c_double),intent(out) :: grad(3,m)
      ! a(100,4), w1(nbd,m)
      !GCC$ ATTRIBUTES NO_ARG_CHECK :: a, w1
    end subroutine
    subroutine qa8_lap3ddlpn_translate_edge_integrand_r64(m,tx,nbd,sxbd,dsxbd,a,w1,line,omega,grad) bind(C)
      import :: c_int64_t,c_double
      integer(c_int64_t),value :: m,nbd
      real(c_double),intent(in) :: tx(3,m),sxbd(3,nbd),dsxbd(3,nbd),a(*),w1(*),line(*),omega(m)
      real(c_double),intent(out) :: grad(3,m)
      ! a(100,4), w1(nbd,m), line(3,nbd,m)
      !GCC$ ATTRIBUTES NO_ARG_CHECK :: a, w1, line
    end subroutine
    subroutine qa8_lap3ddlpnn_translate_edge_integrand_r64(m,tx,nbd,sxbd,dsxbd,a,w1,line,omega,hess) bind(C)
      import :: c_int64_t,c_double
      integer(c_int64_t),value :: m,nbd
      real(c_double),intent(in) :: tx(3,m),sxbd(3,nbd),dsxbd(3,nbd),a(*),w1(*),line(*),omega(m)
      real(c_double),intent(out) :: hess(6,m)
      ! a(100,4), w1(nbd,m), line(nbd,9,m)
      !GCC$ ATTRIBUTES NO_ARG_CHECK :: a, w1, line
    end subroutine
    ! The values of nc densities, an even number, at the targets, K rows for each:
    ! moments(K*m,nc). rot is applied from the left to the rows of a gradient and
    ! to both indices of the Hessian. dlp gets the values of the DLP.
    subroutine qa8_lap3ddlp_edge_translate_r64(m,tx,nbd,sxbd,dsxbd,nc,a,w1,omega,moments) bind(C)
      import :: c_int64_t,c_double
      integer(c_int64_t),value :: m,nbd,nc
      real(c_double),intent(in) :: tx(3,m),sxbd(3,nbd),dsxbd(3,nbd),a(*),w1(*)
      real(c_double),intent(in) :: omega(m)
      real(c_double),intent(inout) :: moments(*)
      ! a(nc,100,4), w1(nbd,m), moments(m,nc)
      !GCC$ ATTRIBUTES NO_ARG_CHECK :: a, w1, moments
    end subroutine
    subroutine qa8_lap3dslp_edge_translate_r64(m,tx,nbd,sxbd,dsxbd,nc,a,b,w1,omega,moments) bind(C)
      import :: c_int64_t,c_double
      integer(c_int64_t),value :: m,nbd,nc
      real(c_double),intent(in) :: tx(3,m),sxbd(3,nbd),dsxbd(3,nbd),a(*),b(*),w1(*)
      real(c_double),intent(in) :: omega(m)
      real(c_double),intent(inout) :: moments(*)
      ! a(nc,100,4), b(nc,121,4), w1(nbd,m), moments(m,nc)
      !GCC$ ATTRIBUTES NO_ARG_CHECK :: a, b, w1, moments
    end subroutine
    subroutine qa8_lap3dslpn_edge_translate_r64(m,tx,nbd,sxbd,dsxbd,nc,a,w1,omega,rot,moments) bind(C)
      import :: c_int64_t,c_double
      integer(c_int64_t),value :: m,nbd,nc
      real(c_double),intent(in) :: tx(3,m),sxbd(3,nbd),dsxbd(3,nbd),a(*),w1(*)
      real(c_double),intent(in) :: omega(m),rot(3,3)
      real(c_double),intent(inout) :: moments(*)
      ! a(nc,100,4), w1(nbd,m), moments(3*m,nc)
      !GCC$ ATTRIBUTES NO_ARG_CHECK :: a, w1, moments
    end subroutine
    subroutine qa8_lap3ddlpn_edge_translate_r64(m,tx,nbd,sxbd,dsxbd,nc,a,w1,line,omega,rot,moments,dlp) bind(C)
      import :: c_int64_t,c_double
      integer(c_int64_t),value :: m,nbd,nc
      real(c_double),intent(in) :: tx(3,m),sxbd(3,nbd),dsxbd(3,nbd),a(*),w1(*)
      real(c_double),intent(in) :: line(*),omega(m),rot(3,3)
      real(c_double),intent(inout) :: moments(*)
      real(c_double),intent(inout),optional :: dlp(*)
      ! a(nc,100,4), w1(nbd,m), line(3,nbd,m), moments(3*m,nc), dlp(m,nc)
      !GCC$ ATTRIBUTES NO_ARG_CHECK :: a, w1, line, moments, dlp
    end subroutine
    subroutine qa8_lap3ddlpnn_edge_translate_r64(m,tx,nbd,sxbd,dsxbd,a,w1,line,omega,rot,moments) bind(C)
      import :: c_int64_t,c_double
      integer(c_int64_t),value :: m,nbd
      real(c_double),intent(in) :: tx(3,m),sxbd(3,nbd),dsxbd(3,nbd),a(*),w1(*)
      real(c_double),intent(in) :: line(*),omega(m),rot(3,3)
      real(c_double),intent(inout) :: moments(*)
      ! a(36,100,4), w1(nbd,m), line(nbd,9,m), moments(6*m,36)
      !GCC$ ATTRIBUTES NO_ARG_CHECK :: a, w1, line, moments
    end subroutine
  end interface
end module

! ======== Stokes ========

! FP64 order-8 Stokes layers: the interfaces of edges_vr8.c. ikernel is as in
! RRQ16: 10 DLP, 11 SLP, 12 SLPn, 13 DLPn, unit viscosity. All arguments are in
! the local frame of the fit, with the normals snx of the edge winding.
! nbd = 3*gl edge nodes sxbd have the tangents dsxbd.
module qa8_sto3d_mod
  use iso_c_binding, only: c_int,c_int32_t,c_int64_t,c_double
  implicit none
  private
  public :: qa8_sto3d_fit, qa8_sto3d_fit_map
  public :: qa8_sto3d_build_fit_r64, qa8_sto3d_build_fit_map_r64
  public :: qa8_sto3d_translate_edge_integrand_r64, qa8_sto3d_edge_translate_r64

  ! The fits of one density, and for the matrix those of the 36 Koornwinder modes.
  type, bind(C) :: qa8_sto3d_fit
    real(c_double) :: coef(12,157),line(36,8)
  end type
  type, bind(C) :: qa8_sto3d_fit_map
    real(c_double) :: coef(144,157),trace(36,144),dn(3,3,36),kappa(36),edge_n(3,36)
  end type

  interface
    subroutine qa8_sto3d_build_fit_r64(ikernel,sx,snx,order,sigma,nbd,sxbd,dsxbd,fit,info) bind(C)
      import :: c_int,c_int32_t,c_int64_t,c_double,qa8_sto3d_fit
      integer(c_int),value :: ikernel
      integer(c_int64_t),value :: nbd
      real(c_double),intent(in) :: sx(3,36),snx(3,36),sigma(3,36),sxbd(3,nbd),dsxbd(3,nbd)
      real(c_double),intent(in) :: order(56,36)
      type(qa8_sto3d_fit),intent(out) :: fit
      integer(c_int32_t),intent(out) :: info
    end subroutine
    ! koorn_v(node,mode) are the modes at the nodes and koorn_u its inverse.
    subroutine qa8_sto3d_build_fit_map_r64(ikernel,sx,snx,order,koorn_u,koorn_v,nbd,sxbd,dsxbd,fit_map,info) bind(C)
      import :: c_int,c_int32_t,c_int64_t,c_double,qa8_sto3d_fit_map
      integer(c_int),value :: ikernel
      integer(c_int64_t),value :: nbd
      real(c_double),intent(in) :: sx(3,36),snx(3,36),koorn_u(36,36),koorn_v(36,36),sxbd(3,nbd),dsxbd(3,nbd)
      real(c_double),intent(in) :: order(56,36,2)
      type(qa8_sto3d_fit_map),intent(out) :: fit_map
      integer(c_int32_t),intent(out) :: info
    end subroutine
    ! tnx are the target normals of the SLPn and DLPn. w1 are the weights of 1/R,
    ! and line those of linepot_sto3d*_edge_weights_r64 for all but the SLP.
    subroutine qa8_sto3d_translate_edge_integrand_r64(ikernel,m,tx,tnx,nbd,sxbd,dsxbd,fit,w1,line,omega,pot) bind(C)
      import :: c_int,c_int64_t,c_double,qa8_sto3d_fit
      integer(c_int),value :: ikernel
      integer(c_int64_t),value :: m,nbd
      real(c_double),intent(in) :: tx(3,m),tnx(3,*),sxbd(3,nbd),dsxbd(3,nbd),w1(*),line(*),omega(m)
      type(qa8_sto3d_fit),intent(in) :: fit
      real(c_double),intent(out) :: pot(3,m)
      ! w1(nbd,m), line(nbd,*)
      !GCC$ ATTRIBUTES NO_ARG_CHECK :: w1, line
    end subroutine
    ! moments: rows 3*j-2:3*j of target j, in the frame of rot'.
    subroutine qa8_sto3d_edge_translate_r64(ikernel,m,tx,tnx,nbd,sxbd,dsxbd,sx,snx,koorn_u,fit_map, &
                                             w1,line,omega,rot,moments) bind(C)
      import :: c_int,c_int64_t,c_double,qa8_sto3d_fit_map
      integer(c_int),value :: ikernel
      integer(c_int64_t),value :: m,nbd
      real(c_double),intent(in) :: tx(3,m),tnx(3,*),sxbd(3,nbd),dsxbd(3,nbd),sx(3,36),snx(3,36),w1(*),line(*)
      real(c_double),intent(in) :: koorn_u(36,36),omega(m),rot(3,3)
      type(qa8_sto3d_fit_map),intent(in) :: fit_map
      real(c_double),intent(inout) :: moments(*)
      ! w1(nbd,m), line(nbd,*), moments(3*m,108)
      !GCC$ ATTRIBUTES NO_ARG_CHECK :: w1, line, moments
    end subroutine
  end interface
end module
