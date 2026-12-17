module quaternion_density_fit_mod
  use, intrinsic :: iso_fortran_env, only: real64, int32, int64
  use, intrinsic :: ieee_arithmetic, only: ieee_fma
  use local_expansion_translation_mod, only: qa16_solid_harmonics_r64
  use quaternion_lu_mod, only: quaternion_factor, quaternion_solve_adjoint, quaternion_solve
#ifdef QUATAPPROX16_APPLE_ARM64
  use qa16_arm_mod, only: qa16_arm_compensated_residual, qa16_arm_build_matrix
#endif
#ifdef QUATAPPROX16_LINUX_X86
  use qa16_x86_mod, only: qa16_x86_available, qa16_x86_build_matrix, qa16_x86_compensated_residual
#endif
  implicit none
  private
  public :: qa16_lap3ddlp_fit_r64, qa16_lap3ddlp_build_matrix_r64

  integer, parameter :: nsource=136, nterms=16, nmodes=(nterms+1)**2
  integer(int32), parameter :: nfit=4*nsource

  ! sigma is the scalar density at the VR nodes, or sigma(:,1:4) the four
  ! quaternion components of a density (RRQ's SLP fits [0; sigma*n] and -F*d).
  ! sigma(m,nsource,4) with transposed=.true. solves md^T*a(j,:,:)=sigma(j,:,:)
  ! for m targets instead, RRQ's MD'\Oadd for the correction rows: sigma holds
  ! each target's moments of the 4*136 coefficients, in the fit's order.
  interface qa16_lap3ddlp_fit_r64
    module procedure fit_scalar, fit_quaternion, fit_transposed
  end interface
  ! qa16_lap3ddlp_build_matrix_r64(sx, md) is RRQ's MD at the 136 VR nodes;
  ! qa16_lap3ddlp_build_matrix_r64(m, x, md) is the same matrix at any m points
  ! x in the patch frame, md(4*m,4*136), RRQ's Mmatrix from l3dtavecevalmat_r64
  ! at its points. Rows c*m+1:(c+1)*m give component c (scalar, i, j, k) of the
  ! extension Q=sum grad(Im h_k)*a_k, so md times reshape(transpose(a),[4*136])
  ! evaluates the fitted extension at x. Its vector part is in the frame's axes.
  interface qa16_lap3ddlp_build_matrix_r64
    module procedure build_matrix_nodes, build_matrix_points
  end interface


contains

  subroutine build_matrix_nodes(sx, md)
    real(real64), intent(in) :: sx(3,nsource)
    real(real64), intent(out) :: md(nfit,nfit)

#ifdef QUATAPPROX16_APPLE_ARM64
    ! The same recurrence for the positive-order gradients only, written in place.
    call qa16_arm_build_matrix(sx,md)
    return
#endif
#ifdef QUATAPPROX16_LINUX_X86
    if (qa16_x86_available() /= 0) then
      call qa16_x86_build_matrix(sx,md)
      return
    end if
#endif
    call build_matrix_points(int(nsource,int64),sx,md)
  end subroutine

  subroutine build_matrix_points(m, x, md)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: x(3,m)
    real(real64), intent(out) :: md(4*m,nfit)
    complex(real64), allocatable :: f(:,:), df(:,:,:)
    integer :: l, p, k, mode

    allocate(f(nmodes,m),df(3,nmodes,m))
    call qa16_solid_harmonics_r64(m,x,f,df)
    md=0.0_real64
    do l=1,nterms
      do p=1,l
        k=l*(l-1)/2+p
        mode=l*l+l+p+1

        ! The DLP fit uses the quaternion gradient blocks with a zero diagonal.
        md(1:m,nsource+k)=-aimag(df(1,mode,:))
        md(1:m,2*nsource+k)=-aimag(df(2,mode,:))
        md(1:m,3*nsource+k)=-aimag(df(3,mode,:))
        md(m+1:2*m,k)=aimag(df(1,mode,:))
        md(m+1:2*m,2*nsource+k)=-aimag(df(3,mode,:))
        md(m+1:2*m,3*nsource+k)=aimag(df(2,mode,:))
        md(2*m+1:3*m,k)=aimag(df(2,mode,:))
        md(2*m+1:3*m,nsource+k)=aimag(df(3,mode,:))
        md(2*m+1:3*m,3*nsource+k)=-aimag(df(1,mode,:))
        md(3*m+1:4*m,k)=aimag(df(3,mode,:))
        md(3*m+1:4*m,nsource+k)=-aimag(df(2,mode,:))
        md(3*m+1:4*m,2*nsource+k)=aimag(df(1,mode,:))
      end do
    end do
  end subroutine

  subroutine fit_scalar(md,sigma,a,lu,pivots)
    real(real64), intent(in) :: md(nfit,nfit), sigma(nsource)
    real(real64), intent(out) :: a(4,nsource)
    real(real64), intent(in), optional :: lu(nsource,nsource,4)
    integer, intent(in), optional :: pivots(nsource)
    real(real64) :: density(nsource,4)

    density=0.0_real64
    density(:,1)=sigma
    call fit_quaternion(md,density,a,lu,pivots)
  end subroutine

  ! lu and pivots, when given, are the factor of md that
  ! qa16_build_closepanel_precomp_r64 keeps, so a fit only solves. Without them
  ! every call factors md.
  subroutine fit_quaternion(md,sigma,a,lu,pivots)
    real(real64), intent(in) :: md(nfit,nfit), sigma(nsource,4)
    real(real64), intent(out) :: a(4,nsource)
    real(real64), intent(in), optional, target :: lu(nsource,nsource,4)
    integer, intent(in), optional, target :: pivots(nsource)
    real(real64), allocatable, target :: own_lu(:,:,:)
    integer, target :: own_pivots(nsource)
    real(real64), pointer, contiguous :: factor(:,:,:)
    integer, pointer, contiguous :: factor_pivots(:)
    real(real64) :: rhs(nsource,4), x(nfit), high(nfit), low(nfit)
    real(real64) :: product, next, part, sum_error
    integer :: info, i, j

    if (present(lu) .and. present(pivots)) then
      factor => lu
      factor_pivots => pivots
    else
      allocate(own_lu(nsource,nsource,4))
      ! A=Q^H for Q=X*i+Y*j+Z*k. The factor and triangular solves stay quaternion-valued.
      own_lu(:,:,1)=0.0_real64
      do j=1,nsource
        do i=1,nsource
          own_lu(i,j,2)=-md(nsource+j,i)
          own_lu(i,j,3)=-md(2*nsource+j,i)
          own_lu(i,j,4)=-md(3*nsource+j,i)
        end do
      end do
      call quaternion_factor(nsource,own_lu,own_pivots,info)
      if (info /= 0) error stop 'quatapprox16: DLP factorization failed'
      factor => own_lu
      factor_pivots => own_pivots
    end if
    rhs=sigma
    call quaternion_solve_adjoint(nsource,factor,factor_pivots,rhs)
    x=reshape(rhs,[nfit])
    ! Residual f-MD*x with an FMA product error and TwoSum accumulation.
    high=reshape(sigma,[nfit])
#ifdef QUATAPPROX16_APPLE_ARM64
    ! The same operations row by row on NEON; returns high+low in high.
    call qa16_arm_compensated_residual(int(nfit,int64),int(nsource,int64),md,x,high)
    low=0.0_real64
#else
    low=0.0_real64
#ifdef QUATAPPROX16_LINUX_X86
    if (qa16_x86_available() /= 0) then
      call qa16_x86_compensated_residual(int(nfit,int64),md,x,high)
    else
#endif
    do j=1,nfit
      do i=1,nfit
        product=-md(i,j)*x(j)
        next=high(i)+product
        part=next-high(i)
        sum_error=(high(i)-(next-part))+(product-part)
        low(i)=low(i)+(ieee_fma(-md(i,j),x(j),-product)+sum_error)
        high(i)=next
      end do
    end do
#ifdef QUATAPPROX16_LINUX_X86
    end if
#endif
#endif
    rhs=reshape(high+low,[nsource,4])
    call quaternion_solve_adjoint(nsource,factor,factor_pivots,rhs)
    a=transpose(reshape(x,[nsource,4])+rhs)
  end subroutine

  ! The transposed solves with the stored factor, without refinement: the rows'
  ! rounding is then a backward error in md.
  subroutine fit_transposed(md,sigma,a,lu,pivots,transposed)
    real(real64), intent(in) :: md(nfit,nfit), sigma(:,:,:)
    real(real64), intent(out) :: a(size(sigma,1),nsource,4)
    real(real64), intent(in) :: lu(nsource,nsource,4)
    integer, intent(in) :: pivots(nsource)
    logical, intent(in) :: transposed

    ! md is the system the factor came from; only the factor is used.
    if (.not.transposed .or. size(sigma,2) /= nsource .or. size(sigma,3) /= 4 .or. size(md) /= nfit*nfit) &
         error stop 'quatapprox16: the batched fit is the transposed solve of sigma(m,136,4)'
    a=sigma
    call quaternion_solve(nsource,size(sigma,1),lu,pivots,a)
  end subroutine

end module
