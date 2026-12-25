! The C kernels of this folder.
module qa16_x86_mod
  use, intrinsic :: iso_c_binding, only: c_bool, c_int, c_int32_t, c_int64_t, c_double, c_double_complex
  implicit none
  private
  public :: qa16_x86_build_matrix, qa16_x86_solid_harmonics, qa16_x86_edge_gradients, qa16_x86_harmonic_pack
  public :: qa16_x86_edge_fields, qa16_x86_compensated_residual, qa16_x86_translate, qa16_x86_omegasdlp
  public :: qa16_x86_quaternion_factor, qa16_x86_extreme, qa16_x86_line_weights
  public :: qa16_x86_adjoint_update, qa16_x86_quaternion_solve, qa16_x86_quaternion_leaf
  public :: qa16_x86_dlp_translate_edge, qa16_x86_slp_translate_edge, qa16_x86_slpn_translate_edge
  public :: qa16_x86_dlpn_translate_edge
  public :: qa16_x86_fit_trace3, qa16_x86_edge_harmonics, qa16_x86_dlp_edge_translate, qa16_x86_slp_edge_translate
  public :: qa16_x86_dlp_edge_moments, qa16_x86_dlpn_backward
  public :: qa16_x86_pack_pair, qa16_x86_dlpnn_backward, qa16_x86_sto_slpn_traces

  interface
    subroutine qa16_x86_pack_pair(rows,cols,ld,ldp,a,b,plus,minus) bind(C)
      import :: c_int32_t, c_double
      integer(c_int32_t), value :: rows,cols,ld,ldp
      real(c_double), intent(in) :: a(*), b(*)
      real(c_double), intent(out) :: plus(*), minus(*)
    end subroutine

    subroutine qa16_x86_line_weights(m,tx,nbd,sxbd,dsxbd,w1,w3,f0,sets,next_target,next_set,weights,lambda) bind(C)
      import :: c_int64_t, c_double
      integer(c_int64_t), value :: m,nbd,sets,next_target,next_set
      real(c_double), intent(in) :: tx(*),sxbd(*),dsxbd(*),w1(*)
      real(c_double), intent(in), optional :: w3(*),f0(*)
      real(c_double), intent(out) :: weights(*),lambda(*)
    end subroutine

    subroutine qa16_x86_solid_harmonics(n,x,f) bind(C)
      import :: c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: n
      real(c_double), intent(in) :: x(*)
      complex(c_double_complex), intent(out) :: f(*)
    end subroutine

    subroutine qa16_x86_dlp_edge_moments(ncol,product,moments) bind(C)
      import :: c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: ncol
      real(c_double), intent(in) :: product(*)
      complex(c_double_complex), intent(inout) :: moments(*)
    end subroutine

    subroutine qa16_x86_dlpn_backward(m,tx,moments,rows,apply) bind(C)
      import :: c_bool, c_int64_t, c_double, c_double_complex
      logical(c_bool), optional, intent(in) :: apply
      integer(c_int64_t), value :: m
      real(c_double), intent(in) :: tx(*)
      complex(c_double_complex), intent(in) :: moments(*)
      real(c_double), intent(out) :: rows(*)
    end subroutine

    subroutine qa16_x86_dlpnn_backward(m,tx,product,low,rows) bind(C)
      import :: c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m
      real(c_double), intent(in) :: tx(*), product(*)
      complex(c_double_complex), intent(in) :: low(*)
      real(c_double), intent(out) :: rows(*)
    end subroutine

    integer(c_int) function qa16_x86_sto_slpn_traces(nedge,x,a,grad,values) bind(C)
      import :: c_int, c_double
      integer(c_int), value :: nedge
      real(c_double), intent(in) :: x(3,136+nedge), a(4,136,544)
      real(c_double), intent(out) :: grad(136,3,544), values(nedge,544)
    end function

    subroutine qa16_x86_fit_trace3(m,x,a,grad,values) bind(C)
      import :: c_int64_t, c_double
      integer(c_int64_t), value :: m
      real(c_double), intent(in) :: x(3,m), a(4,136,3)
      real(c_double), intent(out) :: grad(136,3,3), values(m-136,3)
    end subroutine

    subroutine qa16_x86_edge_harmonics(nbd,edge_basis,harmonics) bind(C)
      import :: c_int64_t, c_double
      integer(c_int64_t), value :: nbd
      real(c_double), intent(in) :: edge_basis(*)
      real(c_double), intent(out) :: harmonics(*)
    end subroutine

    subroutine qa16_x86_dlp_edge_translate(m,tx,product,low,omega,apply) bind(C)
      import :: c_bool, c_int64_t, c_double, c_double_complex
      logical(c_bool), optional, intent(in) :: apply
      integer(c_int64_t), value :: m
      real(c_double), intent(in) :: tx(*), product(*)
      complex(c_double_complex), intent(in) :: low(*)
      real(c_double), intent(out) :: omega(*)
    end subroutine

    subroutine qa16_x86_slp_edge_translate(m,tx,product,low,alpha,chi,apply) bind(C)
      import :: c_bool, c_int64_t, c_double, c_double_complex
      logical(c_bool), optional, intent(in) :: apply
      integer(c_int64_t), value :: m
      real(c_double), intent(in) :: tx(*), product(*)
      complex(c_double_complex), intent(in) :: low(*)
      real(c_double), intent(out) :: alpha(*), chi(*)
    end subroutine

    integer(c_int) function qa16_x86_dlp_translate_edge(m,tx,nbd,sxbd,dsxbd,edge_basis,a,g1,g3,gas,work,f0) &
         bind(C,name='qa16_x86_dlp_translate_edge')
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m, nbd
      real(c_double), intent(in) :: tx(*), sxbd(*), dsxbd(*), edge_basis(*), a(*)
      real(c_double), intent(out) :: g1(*), g3(*), gas(*)
      complex(c_double_complex), intent(out) :: work(*)
      real(c_double), intent(out), optional :: f0(*)
    end function

    integer(c_int) function qa16_x86_slp_translate_edge(m,tx,nbd,sxbd,dsxbd,edge_basis,edge_values,d,g,g1,g3,gas,work,f0) &
         bind(C,name='qa16_x86_slp_translate_edge')
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m, nbd
      real(c_double), intent(in) :: tx(*), sxbd(*), dsxbd(*), edge_basis(*), edge_values(*), d(*), g(*)
      real(c_double), intent(out) :: g1(*), g3(*), gas(*)
      complex(c_double_complex), intent(out) :: work(*)
      real(c_double), intent(out), optional :: f0(*)
    end function

    integer(c_int) function qa16_x86_slpn_translate_edge(m,tx,nbd,sxbd,dsxbd,edge_basis,a,g1,g3,gas,work,f0) &
         bind(C,name='qa16_x86_slpn_translate_edge')
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m, nbd
      real(c_double), intent(in) :: tx(*), sxbd(*), dsxbd(*), edge_basis(*), a(*)
      real(c_double), intent(out) :: g1(*), g3(*), gas(*)
      complex(c_double_complex), intent(out) :: work(*)
      real(c_double), intent(out), optional :: f0(*)
    end function

    integer(c_int) function qa16_x86_dlpn_translate_edge(m,tx,nbd,sxbd,dsxbd,edge_basis,a,g1,g3,g5,gas,work,f0, &
         ssq_id,ssq_weights,ssq_linear,ssq_sum) &
         bind(C,name='qa16_x86_dlpn_translate_edge')
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m, nbd
      real(c_double), intent(in) :: tx(*), sxbd(*), dsxbd(*), edge_basis(*), a(*)
      real(c_double), intent(out) :: g1(*), g3(*), g5(*), gas(*)
      real(c_double), intent(out), optional :: f0(*), ssq_sum(*)
      integer(c_int64_t), intent(in), optional :: ssq_id(*)
      real(c_double), intent(in), optional :: ssq_weights(*), ssq_linear(*)
      complex(c_double_complex), intent(out) :: work(*)
    end function

    subroutine qa16_x86_build_matrix(sx,md) bind(C)
      import c_double
      real(c_double), intent(in) :: sx(*)
      real(c_double), intent(out) :: md(*)
    end subroutine

    subroutine qa16_x86_edge_gradients(nbd,sxbd,fbd) bind(C)
      import c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: nbd
      real(c_double), intent(in) :: sxbd(*)
      complex(c_double_complex), intent(out) :: fbd(*)
    end subroutine

    subroutine qa16_x86_harmonic_pack(m,fields,top,at,dz,up,down,real_index,imag_index,coefficients) bind(C)
      import c_int32_t, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m
      integer(c_int32_t), value :: fields,top
      complex(c_double_complex), intent(in) :: at(*)
      real(c_double), intent(in) :: dz(*),up(*),down(*)
      integer(c_int32_t), intent(in) :: real_index(*),imag_index(*)
      real(c_double), intent(out) :: coefficients(*)
    end subroutine

    integer(c_int) function qa16_x86_extreme(m,ncoeff,at,size,basis,lower,upper) bind(C)
      import c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m, ncoeff, size
      complex(c_double_complex), intent(in) :: at(*)
      real(c_double), intent(in) :: basis(*)
      real(c_double), value :: lower,upper
    end function

    subroutine qa16_x86_edge_fields(count,nbd,sets,tx,sxbd,dsxbd,field,linear,g1,g3,phi,constant,g5,f0,uv) bind(C)
      import c_int64_t, c_double
      integer(c_int64_t), value :: count,nbd,sets
      real(c_double), intent(in) :: tx(*),sxbd(*),dsxbd(*),field(*),linear(*)
      real(c_double), intent(out) :: g1(*),g3(*)
      real(c_double), optional, intent(in) :: phi(*),constant(*),uv(*)
      real(c_double), optional, intent(out) :: g5(*),f0(*)
    end subroutine

    subroutine qa16_x86_compensated_residual(n,md,x,high) bind(C)
      import c_int64_t, c_double
      integer(c_int64_t), value :: n
      real(c_double), intent(in) :: md(*),x(*)
      real(c_double), intent(inout) :: high(*)
    end subroutine

    subroutine qa16_x86_translate(m,tx,a,at,slp,gradient,passes,modes) bind(C)
      import c_int32_t, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m
      integer(c_int32_t), value :: slp,gradient
      integer(c_int32_t), optional, intent(in) :: passes
      real(c_double), intent(in) :: tx(*),a(*)
      complex(c_double_complex), intent(out) :: at(*)
      real(c_double), optional, intent(out) :: modes(*)
    end subroutine

    subroutine qa16_x86_omegasdlp(m,tx,moments,omega,slp,gradient) bind(C)
      import c_int32_t, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m
      integer(c_int32_t), value :: slp,gradient
      real(c_double), intent(in) :: tx(*)
      complex(c_double_complex), intent(in) :: moments(*)
      real(c_double), intent(out) :: omega(*)
    end subroutine

    subroutine qa16_x86_adjoint_update(n,first,count,column,rhs,value) bind(C)
      import c_int32_t, c_double
      integer(c_int32_t), value :: n,first,count
      real(c_double), intent(in) :: column(*),rhs(*)
      real(c_double), intent(inout) :: value(*)
    end subroutine

    integer(c_int32_t) function qa16_x86_quaternion_factor(n,lu,pivots) bind(C)
      import c_int32_t,c_double
      integer(c_int32_t), value :: n
      real(c_double), intent(inout) :: lu(*)
      integer(c_int32_t), intent(out) :: pivots(*)
    end function

    subroutine qa16_x86_quaternion_leaf(n,nrhs,first,last,lu,rhs,inverse) bind(C)
      import :: c_int32_t, c_double
      integer(c_int32_t), value :: n,nrhs,first,last
      real(c_double), intent(in) :: lu(*)
      real(c_double), intent(inout) :: rhs(*)
      real(c_double), intent(in), optional :: inverse(*)
    end subroutine

    subroutine qa16_x86_quaternion_solve(n,nrhs,lu,pivots,inverse,rhs) bind(C)
      import c_int32_t, c_double
      integer(c_int32_t), value :: n,nrhs
      integer(c_int32_t), intent(in) :: pivots(*)
      real(c_double), intent(in) :: lu(*),inverse(*)
      real(c_double), intent(inout) :: rhs(*)
    end subroutine
  end interface
end module

! The kernels of order 16 under the names and arguments they have in every platform folder.
! Each returns 0 when it did the work. Any other value leaves it to the plain code in quatapprox.f90.
module qa16_kernels_mod
  use, intrinsic :: iso_fortran_env, only: real64, int32, int64
  use, intrinsic :: iso_c_binding, only: c_bool, c_int
  use qa16_x86_mod
  use qa16_x86_mod, only: qa16_dlp_translate_edge => qa16_x86_dlp_translate_edge, &
       qa16_dlpn_translate_edge => qa16_x86_dlpn_translate_edge, qa16_slp_translate_edge => qa16_x86_slp_translate_edge, &
       qa16_slpn_translate_edge => qa16_x86_slpn_translate_edge
  implicit none
  public

  ! The fit first tries GMRES on nearly flat patches (here the AVX2 LU costs less).
  logical, parameter :: qa16_use_gmres=.false.

contains

  integer(c_int) function qa16_quaternion_factor(n,lu,pivots,block_size) result(info)
    integer, intent(in) :: n
    real(real64), intent(inout) :: lu(*)
    integer, intent(out) :: pivots(*)
    integer, intent(in), optional :: block_size
    info=qa16_x86_quaternion_factor(n,lu,pivots)
  end function

  integer(c_int) function qa16_quaternion_solve_adjoint(n,lu,pivots,rhs) result(info)
    integer, intent(in) :: n, pivots(*)
    real(real64), intent(in) :: lu(*)
    real(real64), intent(inout) :: rhs(*)
    info=1
  end function

  integer(c_int) function qa16_adjoint_update(n,first,count,column,rhs,value) result(info)
    integer, intent(in) :: n, first, count
    real(real64), intent(in) :: column(*), rhs(*)
    real(real64), intent(inout) :: value(4)
    call qa16_x86_adjoint_update(n,first,count,column,rhs,value)
    info=0
  end function

  integer(c_int) function qa16_quaternion_solve(n,nrhs,lu,pivots,rhs) result(info)
    integer, intent(in) :: n, nrhs, pivots(*)
    real(real64), intent(in) :: lu(n,n,4)
    real(real64), intent(inout) :: rhs(*)
    real(real64) :: inverse(n,4), pivot(4)
    integer :: row, e

    ! For narrow fits the AVX2 leaf costs less than packing the block products.
    info=1
    if (nrhs >= 24) return
    do row=1,n
      e=exponent(maxval(abs(lu(row,row,:))))
      pivot=scale(lu(row,row,:),-e)
      inverse(row,:)=scale([pivot(1),-pivot(2),-pivot(3),-pivot(4)]/sum(pivot*pivot),-e)
    end do
    call qa16_x86_quaternion_solve(n,nrhs,lu,pivots,inverse,rhs)
    info=0
  end function

  integer(c_int) function qa16_quaternion_leaf(n,nrhs,lo,hi,lower,lu,rhs) result(info)
    integer, intent(in) :: n, nrhs, lo, hi
    logical, intent(in) :: lower
    real(real64), intent(in) :: lu(n,n,4)
    real(real64), intent(inout) :: rhs(*)
    real(real64) :: inverse(n,4), pivot(4)
    integer :: row, e

    info=1
    if (hi-lo+1 > 20) return
    info=0
    if (lower) then
      call qa16_x86_quaternion_leaf(n,nrhs,lo-1,hi,lu,rhs)
      return
    end if
    do row=lo,hi
      e=exponent(maxval(abs(lu(row,row,:))))
      pivot=scale(lu(row,row,:),-e)
      inverse(row,:)=scale([pivot(1),-pivot(2),-pivot(3),-pivot(4)]/sum(pivot*pivot),-e)
    end do
    call qa16_x86_quaternion_leaf(n,nrhs,lo-1,hi,lu,rhs,inverse)
  end function

  integer(c_int) function qa16_pack_pair(rows,cols,ld,ldp,a,b,plus,minus) result(info)
    integer, intent(in) :: rows, cols, ld, ldp
    real(real64), intent(in) :: a(*), b(*)
    real(real64), intent(out) :: plus(*), minus(*)
    call qa16_x86_pack_pair(rows,cols,ld,ldp,a,b,plus,minus)
    info=0
  end function

  integer(c_int) function qa16_compensated_residual(n,nblock,md,x,high) result(info)
    integer, intent(in) :: n, nblock
    real(real64), intent(in) :: md(*), x(*)
    real(real64), intent(inout) :: high(*)
    call qa16_x86_compensated_residual(int(n,int64),md,x,high)
    info=0
  end function

  integer(c_int) function qa16_build_matrix(sx,md) result(info)
    real(real64), intent(in) :: sx(*)
    real(real64), intent(out) :: md(*)
    call qa16_x86_build_matrix(sx,md)
    info=0
  end function

  integer(c_int) function qa16_line_weights(m,tx,nbd,sxbd,dsxbd,w1,sets,next_target,next_set,weights,lambda,w3,f0) result(info)
    integer(int64), intent(in) :: m,nbd,sets,next_target,next_set
    real(real64), intent(in) :: tx(*),sxbd(*),dsxbd(*),w1(*)
    real(real64), intent(out) :: weights(*),lambda(*)
    real(real64), intent(in), optional :: w3(*),f0(*)
    info=merge(0,1,mod(nbd,4_int64) == 0)
    if (info == 0) call qa16_x86_line_weights(m,tx,nbd,sxbd,dsxbd,w1,w3,f0,sets,next_target,next_set,weights,lambda)
  end function

  integer(c_int) function qa16_solid_harmonics(n,x,f) result(info)
    integer(int64), intent(in) :: n
    real(real64), intent(in) :: x(*)
    complex(real64), intent(out) :: f(*)
    call qa16_x86_solid_harmonics(n,x,f)
    info=0
  end function

  integer(c_int) function qa16_edge_gradients(nbd,sxbd,fbd) result(info)
    integer(int64), intent(in) :: nbd
    real(real64), intent(in) :: sxbd(*)
    complex(real64), intent(out) :: fbd(*)
    if (nbd > 0) call qa16_x86_edge_gradients(nbd,sxbd,fbd)
    info=0
  end function

  integer(c_int) function qa16_fit_trace3(m,x,a,grad,values) result(info)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: x(3,m), a(4,136,3)
    real(real64), intent(out) :: grad(136,3,3), values(m-136,3)
    call qa16_x86_fit_trace3(m,x,a,grad,values)
    info=0
  end function

  integer(c_int) function qa16_sto_slpn_traces(nedge,x,a,grad,values) result(info)
    integer, intent(in) :: nedge
    real(real64), intent(in) :: x(3,136+nedge), a(4,136,544)
    real(real64), intent(out) :: grad(136,3,544), values(nedge,544)
    info=qa16_x86_sto_slpn_traces(nedge,x,a,grad,values)
  end function

  integer(c_int) function qa16_edge_harmonics(nbd,edge_basis,harmonics) result(info)
    integer(int64), intent(in) :: nbd
    real(real64), intent(in) :: edge_basis(*)
    real(real64), intent(out) :: harmonics(*)
    call qa16_x86_edge_harmonics(nbd,edge_basis,harmonics)
    info=0
  end function

  integer(c_int) function qa16_dlp_edge_moments(m,product,moments) result(info)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: product(*)
    complex(real64), intent(inout) :: moments(*)
    call qa16_x86_dlp_edge_moments(m,product,moments)
    info=0
  end function

  integer(c_int) function qa16_dlp_edge_translate(m,tx,product,low,rows,apply) result(info)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(*), product(*)
    complex(real64), intent(in) :: low(*)
    real(real64), intent(out) :: rows(*)
    logical(c_bool), intent(in), optional :: apply
    call qa16_x86_dlp_edge_translate(m,tx,product,low,rows,apply)
    info=0
  end function

  integer(c_int) function qa16_slp_edge_translate(m,tx,product,low,alpha,chi,apply) result(info)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(*), product(*)
    complex(real64), intent(in) :: low(*)
    real(real64), intent(out) :: alpha(*), chi(*)
    logical(c_bool), intent(in), optional :: apply
    call qa16_x86_slp_edge_translate(m,tx,product,low,alpha,chi,apply)
    info=0
  end function

  integer(c_int) function qa16_dlpn_backward(m,tx,moments,rows,apply) result(info)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(*)
    complex(real64), intent(in) :: moments(*)
    real(real64), intent(out) :: rows(*)
    logical(c_bool), intent(in), optional :: apply
    call qa16_x86_dlpn_backward(m,tx,moments,rows,apply)
    info=0
  end function

  integer(c_int) function qa16_dlpnn_backward(m,tx,product,low,rows) result(info)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(3,m), product(255,3,0:9,m)
    complex(real64), intent(inout) :: low(4,153,0:9,m)
    real(real64), intent(out) :: rows(m,136,4,6)
    call qa16_x86_dlpnn_backward(m,tx,product,low(:,:3,:,:),rows)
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

    call qa16_x86_translate(m,tx,a,at,slp,gradient,passes,modes)
    info=0
  end function

  ! Its transpose.
  integer(c_int) function qa16_omegasdlp(m,tx,moments,omega,slp,gradient) result(info)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(*)
    complex(real64), intent(in) :: moments(*)
    real(real64), intent(inout) :: omega(*)
    integer, intent(in) :: slp, gradient

    call qa16_x86_omegasdlp(m,tx,moments,omega,slp,gradient)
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

    call qa16_x86_harmonic_pack(m,fields,top,at,dz,up,down,real_index,imag_index,coefficients)
    info=0
  end function

  ! Whether an input is out of range: 1 or 0, and -1 where there is no kernel.
  integer(c_int) function qa16_extreme(m,ncoeff,at,size,basis,lower,upper) result(info)
    integer(int64), intent(in) :: m, ncoeff, size
    complex(real64), intent(in) :: at(*)
    real(real64), intent(in) :: basis(*), lower, upper

    info=merge(1,0,qa16_x86_extreme(m,ncoeff,at,size,basis,lower,upper) /= 0)
  end function

  ! The edge integrands from the fields at the edge nodes.
  integer(c_int) function qa16_field_integrands(m,nbd,sets,tx,sxbd,dsxbd,field,linear,g1,g3,phi,constant,g5,f0) result(info)
    integer(int64), intent(in) :: m, nbd, sets
    real(real64), intent(in) :: tx(*), sxbd(*), dsxbd(*), field(*), linear(*)
    real(real64), intent(inout) :: g1(*), g3(*)
    real(real64), intent(in), optional :: phi(*), constant(*)
    real(real64), intent(inout), optional :: g5(*), f0(*)

    call qa16_x86_edge_fields(m,nbd,sets,tx,sxbd,dsxbd,field,linear,g1,g3,phi,constant,g5,f0)
    info=0
  end function

  ! The fields and the integrands in one pass.
  integer(c_int) function qa16_edge_fields(m,tx,nbd,sxbd,dsxbd,edge_basis,at,linear,g1,g3,components, &
       edge_values,constant,g5,f0) result(info)
    integer(int64), intent(in) :: m, nbd, components
    real(real64), intent(in) :: tx(*), sxbd(*), dsxbd(*), edge_basis(*), linear(*)
    complex(real64), intent(in) :: at(*)
    real(real64), intent(inout) :: g1(*), g3(*)
    real(real64), intent(in), optional :: edge_values(*), constant(*)
    real(real64), intent(inout), optional :: g5(*), f0(*)
    info=1
  end function

  ! The Stokes DLPn edge terms, forward and backward.
  integer(c_int) function qa16_sto_dlpn_translate_edge(m,tx,normal,nbd,edge_basis,fit,la,mu,omega,gradomega, &
       line,gas,trace,sym_jac_a) result(info)
    integer(int64), intent(in) :: m, nbd
    real(real64), intent(in) :: tx(*), normal(*), edge_basis(*), fit(*), la(*), mu(*), omega(*), gradomega(*)
    real(real64), intent(inout) :: line(*), gas(*), trace(*), sym_jac_a(*)
    info=1
  end function

  integer(c_int) function qa16_sto_dlpn_backward(m,tx,normal,moments,rows,gradient) result(info)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(*), normal(*)
    complex(real64), intent(in) :: moments(*)
    real(real64), intent(inout) :: rows(*), gradient(*)
    info=1
  end function

end module
