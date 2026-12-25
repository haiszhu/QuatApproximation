! The C kernels of this folder.
! Interfaces to the Apple ARM64 backend in src/apple_arm64.
module qa16_arm_mod
  use, intrinsic :: iso_c_binding, only: c_int, c_int32_t, c_int64_t, c_double, c_double_complex
  implicit none
  private
  public :: qa16_arm_edge_fields, qa16_arm_translate, qa16_arm_omegasdlp
  public :: qa16_arm_quaternion_factor, qa16_arm_quaternion_solve_adjoint, &
       qa16_arm_compensated_residual
  public :: qa16_arm_build_matrix, qa16_arm_fit_trace3, qa16_arm_edge_gradients
  public :: qa16_arm_sto_slpn_traces
  public :: qa16_arm_edge_harmonics, qa16_arm_dlp_edge_moments
  public :: qa16_arm_dlp_translate_edge, qa16_arm_dlp_edge_translate
  public :: qa16_arm_dlpn_translate_edge, qa16_arm_dlpn_backward
  public :: qa16_arm_dlpnn_backward
  public :: qa16_arm_sto_dlpn_translate_edge, qa16_arm_sto_dlpn_backward
  public :: qa16_arm_slpn_translate_edge
  public :: qa16_arm_slp_translate_edge, qa16_arm_slp_edge_translate
  public :: qa16_arm_quaternion_leaf, qa16_arm_pack_pair

  interface
    integer(c_int) function qa16_arm_dlp_translate_edge(m,tx,nbd,sxbd,dsxbd,edge_basis,a,g1,g3,gas,work,f0) &
         bind(C,name='qa16_arm_dlp_translate_edge')
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m, nbd
      real(c_double), intent(in) :: tx(*), sxbd(*), dsxbd(*), edge_basis(*), a(*)
      real(c_double), intent(out) :: g1(*), g3(*), gas(*)
      complex(c_double_complex), intent(out) :: work(*)
      real(c_double), intent(out), optional :: f0(*)
    end function

    integer(c_int) function qa16_arm_dlpn_translate_edge(m,tx,nbd,sxbd,dsxbd,edge_basis,a,g1,g3,g5,gas,work,f0, &
         ssq_id,ssq_weights,ssq_linear,ssq_sum) &
         bind(C,name='qa16_arm_dlpn_translate_edge_ssq')
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m, nbd
      real(c_double), intent(in) :: tx(*), sxbd(*), dsxbd(*), edge_basis(*), a(*)
      real(c_double), intent(out) :: g1(*), g3(*), g5(*), gas(*)
      real(c_double), intent(out), optional :: f0(*), ssq_sum(*)
      integer(c_int64_t), intent(in), optional :: ssq_id(*)
      real(c_double), intent(in), optional :: ssq_weights(*), ssq_linear(*)
      complex(c_double_complex), intent(out) :: work(*)
    end function

    integer(c_int) function qa16_arm_sto_dlpn_translate_edge(m,tx,normal,nbd,edge_basis,fit,la,mu,omega,gradomega, &
         line,gas,trace,sym_jac_a) bind(C,name='qa16_arm_sto_dlpn_translate_edge')
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m, nbd
      real(c_double), intent(in) :: tx(*), normal(*), edge_basis(*), fit(*), la(*), mu(*), omega(*), gradomega(*)
      real(c_double), intent(out) :: line(*), gas(*), trace(*), sym_jac_a(*)
    end function

    integer(c_int) function qa16_arm_slpn_translate_edge(m,tx,nbd,sxbd,dsxbd,edge_basis,a,g1,g3,gas,work,f0) &
         bind(C,name='qa16_arm_slpn_translate_edge')
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m, nbd
      real(c_double), intent(in) :: tx(*), sxbd(*), dsxbd(*), edge_basis(*), a(*)
      real(c_double), intent(out) :: g1(*), g3(*), gas(*)
      complex(c_double_complex), intent(out) :: work(*)
      real(c_double), intent(out), optional :: f0(*)
    end function

    integer(c_int) function qa16_arm_slp_translate_edge(m,tx,nbd,sxbd,dsxbd,edge_basis,edge_values,d,g,g1,g3,gas,work,f0) &
         bind(C,name='qa16_arm_slp_translate_edge')
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m, nbd
      real(c_double), intent(in) :: tx(*), sxbd(*), dsxbd(*), edge_basis(*), edge_values(*), d(*), g(*)
      real(c_double), intent(out) :: g1(*), g3(*), gas(*)
      complex(c_double_complex), intent(out) :: work(*)
      real(c_double), intent(out), optional :: f0(*)
    end function

    subroutine qa16_arm_edge_harmonics(nbd,edge_basis,harmonics) bind(C,name='qa16_arm_edge_harmonics')
      import :: c_int64_t, c_double
      integer(c_int64_t), value :: nbd
      real(c_double), intent(in) :: edge_basis(*)
      real(c_double), intent(out) :: harmonics(*)
    end subroutine

    subroutine qa16_arm_dlp_edge_moments(m,product,moments) bind(C,name='qa16_arm_dlp_edge_moments')
      import :: c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m
      real(c_double), intent(in) :: product(*)
      complex(c_double_complex), intent(inout) :: moments(*)
    end subroutine

    subroutine qa16_arm_dlp_edge_translate(m,tx,product,low,omega) bind(C,name='qa16_arm_dlp_edge_translate')
      import :: c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m
      real(c_double), intent(in) :: tx(*), product(*)
      complex(c_double_complex), intent(in) :: low(*)
      real(c_double), intent(out) :: omega(*)
    end subroutine

    subroutine qa16_arm_slp_edge_translate(m,tx,product,low,alpha,chi) bind(C,name='qa16_arm_slp_edge_translate')
      import :: c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m
      real(c_double), intent(in) :: tx(*), product(*)
      complex(c_double_complex), intent(in) :: low(*)
      real(c_double), intent(out) :: alpha(*), chi(*)
    end subroutine

    ! g1 and g3 of the harmonic-reduced edge integrand: components=1 for the
    ! DLP's, or the SLP's when edge_values and constant are present;
    ! components=4 for its four quaternion components (edge_integrand_packed0123).
    ! Optional DLP f0 returns three field columns per target for components=1
    ! or four for components=4, before contraction with the geometry.
    ! With g5 and f0 (components=1), g1, g3 and g5 of the DLP's gradient and
    ! the field of at(:,:,0,:), for at(4,153,0:3,m) and linear(3,0:3,m).
    ! Returns 0 on success, or 1 without a usable result when an input needs
    ! the direct contraction.
    integer(c_int) function qa16_arm_edge_fields(m,tx,nbd,sxbd,dsxbd,edge_basis,at,linear,g1,g3,components, &
         edge_values,constant,g5,f0) bind(C,name='qa16_arm_edge_fields')
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m, nbd, components
      real(c_double), intent(in) :: tx(*), sxbd(*), dsxbd(*), edge_basis(*), linear(*)
      complex(c_double_complex), intent(in) :: at(*)
      real(c_double), intent(out) :: g1(*), g3(*)
      real(c_double), intent(in), optional :: edge_values(*), constant(*)
      real(c_double), intent(out), optional :: g5(*), f0(*)
    end function

    ! Batched DLP translation for m >= 1 targets whose coefficients passed the range guard.
    subroutine qa16_arm_translate(m,tx,a,at) bind(C,name='qa16_arm_translate')
      import :: c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m
      real(c_double), intent(in) :: tx(*), a(*)
      complex(c_double_complex), intent(out) :: at(*)
    end subroutine

    ! qa16_omegasdlp_r64's reverse translation: moments(4,153,m) and
    ! omega(m,136,4); slp=1 for the SLP translation; gradient=1 for the DLP's
    ! target gradient, moments(4,153,0:3,m) and omega(m,136,4,3).
    subroutine qa16_arm_omegasdlp(m,tx,moments,omega,slp,gradient) bind(C,name='qa16_arm_omegasdlp')
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m
      integer(c_int), value :: slp, gradient
      real(c_double), intent(in) :: tx(*)
      complex(c_double_complex), intent(in) :: moments(*)
      real(c_double), intent(out) :: omega(*)
    end subroutine

    subroutine qa16_arm_dlpn_backward(m,tx,moments,rows) bind(C,name='qa16_arm_dlpn_backward')
      import :: c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m
      real(c_double), intent(in) :: tx(*)
      complex(c_double_complex), intent(in) :: moments(*)
      real(c_double), intent(out) :: rows(*)
    end subroutine

    subroutine qa16_arm_dlpnn_backward(m,tx,moments,rows) bind(C,name='qa16_arm_dlpnn_backward')
      import :: c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m
      real(c_double), intent(in) :: tx(*)
      complex(c_double_complex), intent(in) :: moments(*)
      real(c_double), intent(out) :: rows(*)
    end subroutine

    subroutine qa16_arm_sto_dlpn_backward(m,tx,normal,moments,rows,gradient) bind(C,name='qa16_arm_sto_dlpn_backward')
      import :: c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m
      real(c_double), intent(in) :: tx(*), normal(*)
      complex(c_double_complex), intent(in) :: moments(*)
      real(c_double), intent(out) :: rows(*), gradient(*)
    end subroutine

    ! quaternion_factor on NEON with the trailing update through dgemm; -1
    ! leaves lu unchanged for a nonfinite entry.
    integer(c_int) function qa16_arm_quaternion_factor(n,lu,pivots,block_size) &
         bind(C,name='qa16_arm_quaternion_factor')
      import :: c_int, c_int32_t, c_double
      integer(c_int32_t), value :: n, block_size
      real(c_double), intent(inout) :: lu(*)
      integer(c_int32_t), intent(out) :: pivots(*)
    end function

    subroutine qa16_arm_quaternion_solve_adjoint(n,lu,pivots,rhs) &
         bind(C,name='qa16_arm_quaternion_solve_adjoint')
      import :: c_int32_t, c_double
      integer(c_int32_t), value :: n
      real(c_double), intent(in) :: lu(*)
      integer(c_int32_t), intent(in) :: pivots(*)
      real(c_double), intent(inout) :: rhs(*)
    end subroutine

    ! Rows [first,last) in zero-based indexing. Only upper leaves need inverse pivots.
    subroutine qa16_arm_quaternion_leaf(first,last,lu,rhs,inverse) bind(C,name='qa16_arm_quaternion_leaf')
      import :: c_int32_t, c_double
      integer(c_int32_t), value :: first, last
      real(c_double), intent(in) :: lu(*)
      real(c_double), intent(inout) :: rhs(*)
      real(c_double), intent(in), optional :: inverse(*)
    end subroutine

    subroutine qa16_arm_pack_pair(rows,cols,ld,ldp,a,b,plus,minus) bind(C,name='qa16_arm_pack_pair')
      import :: c_int32_t, c_double
      integer(c_int32_t), value :: rows, cols, ld, ldp
      real(c_double), intent(in) :: a(*), b(*)
      real(c_double), intent(out) :: plus(*), minus(*)
    end subroutine

    ! high <- high - md*x, compensated; zero diagonal blocks of order nblock are skipped.
    subroutine qa16_arm_compensated_residual(n,nblock,md,x,high) &
         bind(C,name='qa16_arm_compensated_residual')
      import :: c_int64_t, c_double
      integer(c_int64_t), value :: n, nblock
      real(c_double), intent(in) :: md(*), x(*)
      real(c_double), intent(inout) :: high(*)
    end subroutine

    subroutine qa16_arm_build_matrix(sx,md) bind(C,name='qa16_arm_build_matrix')
      import :: c_double
      real(c_double), intent(in) :: sx(*)
      real(c_double), intent(out) :: md(*)
    end subroutine

    subroutine qa16_arm_fit_trace3(m,x,a,grad,values) bind(C,name='qa16_arm_fit_trace3')
      import :: c_int64_t, c_double
      integer(c_int64_t), value :: m
      real(c_double), intent(in) :: x(3,m), a(4,136,3)
      real(c_double), intent(out) :: grad(136,3,3), values(m-136,3)
    end subroutine

    integer(c_int) function qa16_arm_sto_slpn_traces(nedge,x,a,grad,values) bind(C,name='qa16_arm_sto_slpn_traces')
      import :: c_int, c_double
      integer(c_int), value :: nedge
      real(c_double), intent(in) :: x(3,136+nedge), a(4,136,544)
      real(c_double), intent(out) :: grad(136,3,544), values(nedge,544)
    end function

    subroutine qa16_arm_edge_gradients(nbd,sxbd,fbd) bind(C,name='qa16_arm_edge_gradients')
      import :: c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: nbd
      real(c_double), intent(in) :: sxbd(*)
      complex(c_double_complex), intent(out) :: fbd(*)
    end subroutine
  end interface
end module

! The kernels of order 16 under the names and arguments they have in every platform folder.
! Each returns 0 when it did the work. Any other value leaves it to the plain code in quatapprox.f90.
module qa16_kernels_mod
  use, intrinsic :: iso_fortran_env, only: real64, int32, int64
  use, intrinsic :: iso_c_binding, only: c_bool, c_int
  use qa16_arm_mod
  use qa16_arm_mod, only: qa16_dlp_translate_edge => qa16_arm_dlp_translate_edge, &
       qa16_dlpn_translate_edge => qa16_arm_dlpn_translate_edge, qa16_slp_translate_edge => qa16_arm_slp_translate_edge, &
       qa16_slpn_translate_edge => qa16_arm_slpn_translate_edge, qa16_edge_fields => qa16_arm_edge_fields, &
       qa16_sto_dlpn_translate_edge => qa16_arm_sto_dlpn_translate_edge
  implicit none
  public

  ! The fit first tries GMRES on nearly flat patches (the NEON LU costs more).
  logical, parameter :: qa16_use_gmres=.true.

contains

  integer(c_int) function qa16_quaternion_factor(n,lu,pivots,block_size) result(info)
    integer, intent(in) :: n
    real(real64), intent(inout) :: lu(*)
    integer, intent(out) :: pivots(*)
    integer, intent(in), optional :: block_size
    integer :: step

    step=12
    if (present(block_size)) step=max(1,block_size)
    info=qa16_arm_quaternion_factor(n,lu,pivots,step)
  end function

  integer(c_int) function qa16_quaternion_solve_adjoint(n,lu,pivots,rhs) result(info)
    integer, intent(in) :: n, pivots(*)
    real(real64), intent(in) :: lu(*)
    real(real64), intent(inout) :: rhs(*)
    call qa16_arm_quaternion_solve_adjoint(n,lu,pivots,rhs)
    info=0
  end function

  integer(c_int) function qa16_adjoint_update(n,first,count,column,rhs,value) result(info)
    integer, intent(in) :: n, first, count
    real(real64), intent(in) :: column(*), rhs(*)
    real(real64), intent(inout) :: value(4)
    info=1
  end function

  integer(c_int) function qa16_quaternion_solve(n,nrhs,lu,pivots,rhs) result(info)
    integer, intent(in) :: n, nrhs, pivots(*)
    real(real64), intent(in) :: lu(n,n,4)
    real(real64), intent(inout) :: rhs(*)
    ! The plain blocked solve calls qa16_quaternion_leaf.
    info=1
  end function

  integer(c_int) function qa16_quaternion_leaf(n,nrhs,lo,hi,lower,lu,rhs) result(info)
    integer, intent(in) :: n, nrhs, lo, hi
    logical, intent(in) :: lower
    real(real64), intent(in) :: lu(n,n,4)
    real(real64), intent(inout) :: rhs(*)
    real(real64) :: inverse(4,20), pivot(4)
    integer :: row, e

    ! The 136-mode solve splits into 16- and 20-row diagonal blocks.
    info=1
    if (n /= 136 .or. nrhs /= 136 .or. hi-lo+1 > 20) return
    info=0
    if (lower) then
      call qa16_arm_quaternion_leaf(lo-1,hi,lu,rhs)
      return
    end if
    do row=lo,hi
      e=exponent(maxval(abs(lu(row,row,:))))
      pivot=scale(lu(row,row,:),-e)
      inverse(:,row-lo+1)=scale([pivot(1),-pivot(2),-pivot(3),-pivot(4)]/sum(pivot*pivot),-e)
    end do
    call qa16_arm_quaternion_leaf(lo-1,hi,lu,rhs,inverse)
  end function

  integer(c_int) function qa16_pack_pair(rows,cols,ld,ldp,a,b,plus,minus) result(info)
    integer, intent(in) :: rows, cols, ld, ldp
    real(real64), intent(in) :: a(*), b(*)
    real(real64), intent(out) :: plus(*), minus(*)
    call qa16_arm_pack_pair(rows,cols,ld,ldp,a,b,plus,minus)
    info=0
  end function

  integer(c_int) function qa16_compensated_residual(n,nblock,md,x,high) result(info)
    integer, intent(in) :: n, nblock
    real(real64), intent(in) :: md(*), x(*)
    real(real64), intent(inout) :: high(*)
    call qa16_arm_compensated_residual(int(n,int64),int(nblock,int64),md,x,high)
    info=0
  end function

  integer(c_int) function qa16_build_matrix(sx,md) result(info)
    real(real64), intent(in) :: sx(*)
    real(real64), intent(out) :: md(*)
    call qa16_arm_build_matrix(sx,md)
    info=0
  end function

  ! No NEON kernel yet for the next two: the plain code of quatapprox.f90 runs. To be optimized for this platform.
  integer(c_int) function qa16_line_weights(m,tx,nbd,sxbd,dsxbd,w1,sets,next_target,next_set,weights,lambda,w3,f0) result(info)
    integer(int64), intent(in) :: m,nbd,sets,next_target,next_set
    real(real64), intent(in) :: tx(*),sxbd(*),dsxbd(*),w1(*)
    real(real64), intent(inout) :: weights(*),lambda(*)
    real(real64), intent(in), optional :: w3(*),f0(*)
    info=1
  end function

  integer(c_int) function qa16_solid_harmonics(n,x,f) result(info)
    integer(int64), intent(in) :: n
    real(real64), intent(in) :: x(*)
    complex(real64), intent(inout) :: f(*)
    info=1
  end function

  integer(c_int) function qa16_edge_gradients(nbd,sxbd,fbd) result(info)
    integer(int64), intent(in) :: nbd
    real(real64), intent(in) :: sxbd(*)
    complex(real64), intent(out) :: fbd(*)
    if (nbd > 0) call qa16_arm_edge_gradients(nbd,sxbd,fbd)
    info=0
  end function

  integer(c_int) function qa16_fit_trace3(m,x,a,grad,values) result(info)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: x(3,m), a(4,136,3)
    real(real64), intent(out) :: grad(136,3,3), values(m-136,3)
    call qa16_arm_fit_trace3(m,x,a,grad,values)
    info=0
  end function

  integer(c_int) function qa16_sto_slpn_traces(nedge,x,a,grad,values) result(info)
    integer, intent(in) :: nedge
    real(real64), intent(in) :: x(3,136+nedge), a(4,136,544)
    real(real64), intent(out) :: grad(136,3,544), values(nedge,544)
    info=qa16_arm_sto_slpn_traces(nedge,x,a,grad,values)
  end function

  integer(c_int) function qa16_edge_harmonics(nbd,edge_basis,harmonics) result(info)
    integer(int64), intent(in) :: nbd
    real(real64), intent(in) :: edge_basis(*)
    real(real64), intent(out) :: harmonics(*)
    call qa16_arm_edge_harmonics(nbd,edge_basis,harmonics)
    info=0
  end function

  integer(c_int) function qa16_dlp_edge_moments(m,product,moments) result(info)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: product(*)
    complex(real64), intent(inout) :: moments(*)
    call qa16_arm_dlp_edge_moments(m,product,moments)
    info=0
  end function

  integer(c_int) function qa16_dlp_edge_translate(m,tx,product,low,rows,apply) result(info)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(*), product(*)
    complex(real64), intent(in) :: low(*)
    real(real64), intent(out) :: rows(*)
    logical(c_bool), intent(in), optional :: apply
    call qa16_arm_dlp_edge_translate(m,tx,product,low,rows)
    info=0
  end function

  integer(c_int) function qa16_slp_edge_translate(m,tx,product,low,alpha,chi,apply) result(info)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(*), product(*)
    complex(real64), intent(in) :: low(*)
    real(real64), intent(out) :: alpha(*), chi(*)
    logical(c_bool), intent(in), optional :: apply
    call qa16_arm_slp_edge_translate(m,tx,product,low,alpha,chi)
    info=0
  end function

  integer(c_int) function qa16_dlpn_backward(m,tx,moments,rows,apply) result(info)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(*)
    complex(real64), intent(in) :: moments(*)
    real(real64), intent(out) :: rows(*)
    logical(c_bool), intent(in), optional :: apply
    call qa16_arm_dlpn_backward(m,tx,moments,rows)
    info=0
  end function

  integer(c_int) function qa16_dlpnn_backward(m,tx,product,low,rows) result(info)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(3,m), product(255,3,0:9,m)
    complex(real64), intent(inout) :: low(4,153,0:9,m)
    real(real64), intent(out) :: rows(m,136,4,6)
    call qa16_arm_dlp_edge_moments(10*m,product,low)
    call qa16_arm_dlpnn_backward(m,tx,low,rows)
    info=0
  end function

  ! The translation LocLoc of the fit to the targets, slp and gradient 0 or 1. With passes and modes, that of the edge projection.
  integer(c_int) function qa16_translate(m,tx,a,at,slp,gradient,passes,modes) result(info)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(*), a(*)
    complex(real64), intent(inout) :: at(*)
    integer, intent(in) :: slp, gradient
    integer, intent(in), optional :: passes
    real(real64), intent(inout), optional :: modes(*)

    ! translate_batched is as fast for the other translations.
    info=1
    if (slp /= 0 .or. gradient /= 0 .or. present(passes)) return
    call qa16_arm_translate(m,tx,a,at)
    info=0
  end function

  ! Its transpose.
  integer(c_int) function qa16_omegasdlp(m,tx,moments,omega,slp,gradient) result(info)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(*)
    complex(real64), intent(in) :: moments(*)
    real(real64), intent(inout) :: omega(*)
    integer, intent(in) :: slp, gradient

    call qa16_arm_omegasdlp(m,tx,moments,omega,slp,gradient)
    info=0
  end function

  ! The harmonic coefficients of the fields.
  integer(c_int) function qa16_harmonic_pack(m,fields,top,at,dz,up,down,real_index,imag_index,coefficients) result(info)
    integer(int64), intent(in) :: m
    integer(int32), intent(in) :: fields
    integer, intent(in) :: top
    complex(real64), intent(in) :: at(*)
    real(real64), intent(in) :: dz(*), up(*), down(*)
    integer(int32), intent(in) :: real_index(*), imag_index(*)
    real(real64), intent(inout) :: coefficients(*)
    info=1
  end function

  ! Whether an input is out of range: 1 or 0, and -1 where there is no kernel.
  integer(c_int) function qa16_extreme(m,ncoeff,at,size,basis,lower,upper) result(info)
    integer(int64), intent(in) :: m, ncoeff, size
    complex(real64), intent(in) :: at(*)
    real(real64), intent(in) :: basis(*), lower, upper
    info=-1
  end function

  ! The edge integrands from the fields at the edge nodes.
  integer(c_int) function qa16_field_integrands(m,nbd,sets,tx,sxbd,dsxbd,field,linear,g1,g3,phi,constant,g5,f0) result(info)
    integer(int64), intent(in) :: m, nbd, sets
    real(real64), intent(in) :: tx(*), sxbd(*), dsxbd(*), field(*), linear(*)
    real(real64), intent(inout) :: g1(*), g3(*)
    real(real64), intent(in), optional :: phi(*), constant(*)
    real(real64), intent(inout), optional :: g5(*), f0(*)
    info=1
  end function

  integer(c_int) function qa16_sto_dlpn_backward(m,tx,normal,moments,rows,gradient) result(info)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(*), normal(*)
    complex(real64), intent(in) :: moments(*)
    real(real64), intent(inout) :: rows(*), gradient(*)

    call qa16_arm_sto_dlpn_backward(m,tx,normal,moments,rows,gradient)
    info=0
  end function

end module
