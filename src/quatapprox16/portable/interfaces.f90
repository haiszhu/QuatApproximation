! The kernels of a machine without tuned code.
! The kernels of order 16 under the names and arguments they have in every platform folder.
! Each returns 0 when it did the work. Any other value leaves it to the plain code in quatapprox.f90.
! There are none in this folder yet: every routine takes the plain code. To be optimized for a platform later.
module qa16_kernels_mod
  use, intrinsic :: iso_fortran_env, only: real64, int32, int64
  use, intrinsic :: iso_c_binding, only: c_bool, c_int
  implicit none
  public

  ! The fit first tries GMRES on nearly flat patches (the plain LU costs more).
  logical, parameter :: qa16_use_gmres=.true.

contains

  integer(c_int) function qa16_quaternion_factor(n,lu,pivots,block_size) result(info)
    integer, intent(in) :: n
    real(real64), intent(inout) :: lu(*)
    integer, intent(inout) :: pivots(*)
    integer, intent(in), optional :: block_size
    info=-1                                                  ! a positive one is a singular column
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
    info=1
  end function

  integer(c_int) function qa16_quaternion_solve(n,nrhs,lu,pivots,rhs) result(info)
    integer, intent(in) :: n, nrhs, pivots(*)
    real(real64), intent(in) :: lu(n,n,4)
    real(real64), intent(inout) :: rhs(*)
    info=1
  end function

  integer(c_int) function qa16_quaternion_leaf(n,nrhs,lo,hi,lower,lu,rhs) result(info)
    integer, intent(in) :: n, nrhs, lo, hi
    logical, intent(in) :: lower
    real(real64), intent(in) :: lu(n,n,4)
    real(real64), intent(inout) :: rhs(*)
    info=1
  end function

  integer(c_int) function qa16_pack_pair(rows,cols,ld,ldp,a,b,plus,minus) result(info)
    integer, intent(in) :: rows, cols, ld, ldp
    real(real64), intent(in) :: a(*), b(*)
    real(real64), intent(inout) :: plus(*), minus(*)
    info=1
  end function

  integer(c_int) function qa16_compensated_residual(n,nblock,md,x,high) result(info)
    integer, intent(in) :: n, nblock
    real(real64), intent(in) :: md(*), x(*)
    real(real64), intent(inout) :: high(*)
    info=1
  end function

  integer(c_int) function qa16_build_matrix(sx,md) result(info)
    real(real64), intent(in) :: sx(*)
    real(real64), intent(inout) :: md(*)
    info=1
  end function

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
    complex(real64), intent(inout) :: fbd(*)
    info=1
  end function

  integer(c_int) function qa16_fit_trace3(m,x,a,grad,values) result(info)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: x(3,m), a(4,136,3)
    real(real64), intent(inout) :: grad(136,3,3), values(m-136,3)
    info=1
  end function

  integer(c_int) function qa16_sto_slpn_traces(nedge,x,a,grad,values) result(info)
    integer, intent(in) :: nedge
    real(real64), intent(in) :: x(3,136+nedge), a(4,136,544)
    real(real64), intent(inout) :: grad(136,3,544), values(nedge,544)
    info=1
  end function

  integer(c_int) function qa16_edge_harmonics(nbd,edge_basis,harmonics) result(info)
    integer(int64), intent(in) :: nbd
    real(real64), intent(in) :: edge_basis(*)
    real(real64), intent(inout) :: harmonics(*)
    info=1
  end function

  integer(c_int) function qa16_dlp_edge_moments(m,product,moments) result(info)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: product(*)
    complex(real64), intent(inout) :: moments(*)
    info=1
  end function

  integer(c_int) function qa16_dlp_edge_translate(m,tx,product,low,rows,apply) result(info)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(*), product(*)
    complex(real64), intent(in) :: low(*)
    real(real64), intent(inout) :: rows(*)
    logical(c_bool), intent(in), optional :: apply
    info=1
  end function

  integer(c_int) function qa16_slp_edge_translate(m,tx,product,low,alpha,chi,apply) result(info)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(*), product(*)
    complex(real64), intent(in) :: low(*)
    real(real64), intent(inout) :: alpha(*), chi(*)
    logical(c_bool), intent(in), optional :: apply
    info=1
  end function

  integer(c_int) function qa16_dlpn_backward(m,tx,moments,rows,apply) result(info)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(*)
    complex(real64), intent(in) :: moments(*)
    real(real64), intent(inout) :: rows(*)
    logical(c_bool), intent(in), optional :: apply
    info=1
  end function

  integer(c_int) function qa16_dlpnn_backward(m,tx,product,low,rows) result(info)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(3,m), product(255,3,0:9,m)
    complex(real64), intent(inout) :: low(4,153,0:9,m)
    real(real64), intent(inout) :: rows(m,136,4,6)
    info=1
  end function

  ! The translation LocLoc of the fit to the targets, slp and gradient 0 or 1. With passes and modes, that of the edge projection.
  integer(c_int) function qa16_translate(m,tx,a,at,slp,gradient,passes,modes) result(info)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(*), a(*)
    complex(real64), intent(inout) :: at(*)
    integer, intent(in) :: slp, gradient
    integer, intent(in), optional :: passes
    real(real64), intent(inout), optional :: modes(*)
    info=1
  end function

  ! Its transpose.
  integer(c_int) function qa16_omegasdlp(m,tx,moments,omega,slp,gradient) result(info)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(*)
    complex(real64), intent(in) :: moments(*)
    real(real64), intent(inout) :: omega(*)
    integer, intent(in) :: slp, gradient
    info=1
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

  ! The translation and the edge integrands in one pass.
  integer(c_int) function qa16_dlp_translate_edge(m,tx,nbd,sxbd,dsxbd,edge_basis,a,g1,g3,gas,work,f0) result(info)
    integer(int64), intent(in) :: m, nbd
    real(real64), intent(in) :: tx(*), sxbd(*), dsxbd(*), edge_basis(*), a(*)
    real(real64), intent(inout) :: g1(*), g3(*), gas(*)
    complex(real64), intent(inout) :: work(*)
    real(real64), intent(inout), optional :: f0(*)
    info=1
  end function

  integer(c_int) function qa16_slpn_translate_edge(m,tx,nbd,sxbd,dsxbd,edge_basis,a,g1,g3,gas,work,f0) result(info)
    integer(int64), intent(in) :: m, nbd
    real(real64), intent(in) :: tx(*), sxbd(*), dsxbd(*), edge_basis(*), a(*)
    real(real64), intent(inout) :: g1(*), g3(*), gas(*)
    complex(real64), intent(inout) :: work(*)
    real(real64), intent(inout), optional :: f0(*)
    info=1
  end function

  integer(c_int) function qa16_slp_translate_edge(m,tx,nbd,sxbd,dsxbd,edge_basis,edge_values,d,g,g1,g3,gas,work,f0) result(info)
    integer(int64), intent(in) :: m, nbd
    real(real64), intent(in) :: tx(*), sxbd(*), dsxbd(*), edge_basis(*), edge_values(*), d(*), g(*)
    real(real64), intent(inout) :: g1(*), g3(*), gas(*)
    complex(real64), intent(inout) :: work(*)
    real(real64), intent(inout), optional :: f0(*)
    info=1
  end function

  integer(c_int) function qa16_dlpn_translate_edge(m,tx,nbd,sxbd,dsxbd,edge_basis,a,g1,g3,g5,gas,work,f0, &
       ssq_id,ssq_weights,ssq_linear,ssq_sum) result(info)
    integer(int64), intent(in) :: m, nbd
    real(real64), intent(in) :: tx(*), sxbd(*), dsxbd(*), edge_basis(*), a(*)
    real(real64), intent(inout) :: g1(*), g3(*), g5(*), gas(*)
    complex(real64), intent(inout) :: work(*)
    real(real64), intent(inout), optional :: f0(*), ssq_sum(*)
    integer(int64), intent(in), optional :: ssq_id(*)
    real(real64), intent(in), optional :: ssq_weights(*), ssq_linear(*)
    info=1
  end function

end module
