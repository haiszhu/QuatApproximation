module qa16_x86_mod
  use, intrinsic :: iso_c_binding, only: c_int, c_int32_t, c_int64_t, c_double, c_double_complex
  implicit none
  private
  public :: qa16_x86_build_matrix, qa16_x86_edge_gradients, qa16_x86_harmonic_pack
  public :: qa16_x86_edge_fields, qa16_x86_compensated_residual, qa16_x86_translate, qa16_x86_omegasdlp
  public :: qa16_x86_panel, qa16_x86_extreme
  public :: qa16_x86_adjoint_update, qa16_x86_schur_update, qa16_x86_quaternion_solve
  public :: qa16_x86_dlp_translate_edge, qa16_x86_slp_translate_edge, qa16_x86_slpn_translate_edge
  public :: qa16_x86_dlpn_translate_edge, qa16_x86_dlpnn_translate_edge
  public :: qa16_x86_fit_trace3, qa16_x86_edge_harmonics, qa16_x86_dlp_edge_translate, qa16_x86_slp_edge_translate

  interface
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

    subroutine qa16_x86_dlp_edge_translate(m,tx,product,low,omega) bind(C)
      import :: c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m
      real(c_double), intent(in) :: tx(*), product(*)
      complex(c_double_complex), intent(in) :: low(*)
      real(c_double), intent(out) :: omega(*)
    end subroutine

    subroutine qa16_x86_slp_edge_translate(m,tx,product,low,alpha,chi) bind(C)
      import :: c_int64_t, c_double, c_double_complex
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

    integer(c_int) function qa16_x86_dlpnn_translate_edge(m,tx,nbd,edge_basis,a,la,mu,line,gas) &
         bind(C,name='qa16_x86_dlpnn_translate_edge')
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m, nbd
      real(c_double), intent(in) :: tx(*), edge_basis(*), a(*), la(*), mu(*)
      real(c_double), intent(out) :: line(*), gas(*)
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
