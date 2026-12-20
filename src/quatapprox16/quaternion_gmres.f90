! One VR16 fit with a scalar or quaternion right-hand side. All matrices use Fortran column-major storage.
! Reference tables are read-only and common to all panels of the same rule.
module quaternion_gmres_mod
  use iso_c_binding, only: dp=>c_double, ci=>c_int
  implicit none
  private
  public :: quaternion_gmres_quadratic
#ifdef QUATAPPROX16_APPLE_ARM64
  public :: quaternion_gmres_quadratic_slpn
#endif
  integer, parameter :: n=136

  interface
    ! md is the original pure-quaternion gradient matrix from
    ! qa16_lap3ddlp_build_matrix_r64. The NEON product and compensated
    ! residual reconstruct all blocks from the first block column.
    ! zref_inv and dxi,deta refer to the
    ! equilateral triangle with corners (1,0), (-1/2,+/-sqrt(3)/2).
    ! ainv inverts its upper triangular affine map in the local panel frame.
    ! delta2 is the projected 3D displacement in that same frame.
    ! info=0 accepts the solution, 1 means residual above tol, 2 breakdown,
    ! -1 invalid controls. niter counts Arnoldi steps across restarts.
    subroutine quaternion_gmres_quadratic(md,sigma,a,zref_inv,dxi,deta,ainv,delta2, &
        omega,ncorr,tol,maxiter,niter,relres,info) bind(C,name='qa16_quaternion_gmres_quadratic')
      import :: dp,ci,n
      real(dp), intent(in) :: md(4*n,4*n),sigma(n),zref_inv(n,n),dxi(n,n),deta(n,n)
      real(dp), intent(in) :: ainv(2,2),delta2(3,n),omega,tol
      integer(ci), intent(in) :: ncorr,maxiter
      real(dp), intent(out) :: a(4,n),relres
      integer(ci), intent(out) :: niter,info
    end subroutine
#ifdef QUATAPPROX16_APPLE_ARM64

    ! SLPn fits one quaternion per node, [0, sigma * local normal].
    ! The stopping criterion uses the norm of the entire right-hand side.
    subroutine quaternion_gmres_quadratic_slpn(md,density,a,zref_inv,dxi,deta,ainv,delta2, &
        omega,ncorr,tol,maxiter,niter,relres,info) bind(C,name='qa16_quaternion_gmres_quadratic_slpn')
      import :: dp,ci,n
      real(dp), intent(in) :: md(4*n,4*n),density(n,4),zref_inv(n,n),dxi(n,n),deta(n,n)
      real(dp), intent(in) :: ainv(2,2),delta2(3,n),omega,tol
      integer(ci), intent(in) :: ncorr,maxiter
      real(dp), intent(out) :: a(4,n),relres
      integer(ci), intent(out) :: niter,info
    end subroutine
#endif
  end interface
end module
