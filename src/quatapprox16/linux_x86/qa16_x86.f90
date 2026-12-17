module qa16_x86_mod
  use, intrinsic :: iso_c_binding, only: c_int, c_int32_t, c_int64_t, c_double, c_double_complex
  implicit none
  private
  public :: qa16_x86_available, qa16_x86_build_matrix, qa16_x86_edge_gradients, qa16_x86_harmonic_pack
  public :: qa16_x86_displacement, qa16_x86_edge_fields, qa16_x86_compensated_residual, qa16_x86_gemm, qa16_x86_pack_translation

  public :: qa16_x86_omegasdlp

  public :: qa16_x86_panel, qa16_x86_extreme
  public :: qa16_x86_adjoint_update, qa16_x86_schur_update, qa16_x86_quaternion_solve

  interface
    integer(c_int) function qa16_x86_available() bind(C)
      import c_int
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

    subroutine qa16_x86_harmonic_pack(m,fields,at,dz,up,down,real_index,imag_index,coefficients) bind(C)
      import c_int32_t, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m
      integer(c_int32_t), value :: fields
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

    subroutine qa16_x86_edge_fields(count,nbd,sets,tx,sxbd,dsxbd,field,linear,g1,g3,phi,constant,g5,f0) bind(C)
      import c_int64_t, c_double
      integer(c_int64_t), value :: count,nbd,sets
      real(c_double), intent(in) :: tx(*),sxbd(*),dsxbd(*),field(*),linear(*)
      real(c_double), intent(out) :: g1(*),g3(*)
      real(c_double), optional, intent(in) :: phi(*),constant(*)
      real(c_double), optional, intent(out) :: g5(*),f0(*)
    end subroutine

    subroutine qa16_x86_compensated_residual(n,md,x,high) bind(C)
      import c_int64_t, c_double
      integer(c_int64_t), value :: n
      real(c_double), intent(in) :: md(*),x(*)
      real(c_double), intent(inout) :: high(*)
    end subroutine

    subroutine qa16_x86_gemm(m,n,k,a,lda,b,ldb,c,ldc) bind(C)
      import c_int32_t, c_double
      integer(c_int32_t), value :: m,n,k,lda,ldb,ldc
      real(c_double), intent(in) :: a(*),b(*)
      real(c_double), intent(inout) :: c(*)
    end subroutine

    subroutine qa16_x86_displacement(count,tx,re,im,ld_re,ld_im,top,slots) bind(C)
      import c_int32_t, c_int64_t, c_double
      integer(c_int64_t), value :: count
      integer(c_int32_t), value :: ld_re,ld_im,top,slots
      real(c_double), intent(in) :: tx(*)
      real(c_double), intent(out) :: re(*),im(*)
    end subroutine

    subroutine qa16_x86_pack_translation(rows,columns,re,im,out) bind(C)
      import c_int32_t, c_double, c_double_complex
      integer(c_int32_t), value :: rows,columns
      real(c_double), intent(in) :: re(*),im(*)
      complex(c_double_complex), intent(out) :: out(*)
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

    integer(c_int32_t) function qa16_x86_panel(n,first,last,lu,pivots,scores) bind(C)
      import c_int32_t,c_double
      integer(c_int32_t), value :: n,first,last
      real(c_double), intent(inout) :: lu(*)
      integer(c_int32_t), intent(inout) :: pivots(*)
      real(c_double), intent(out) :: scores(*)
    end function

    subroutine qa16_x86_schur_update(n,first,last,lu) bind(C)
      import c_int32_t, c_double
      integer(c_int32_t), value :: n,first,last
      real(c_double), intent(inout) :: lu(*)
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
