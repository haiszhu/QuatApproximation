! Interfaces to the Apple ARM64 backend in src/apple_arm64.
! Batched DLP translation selects NEON or SME inside qa16_arm_translate.
module qa16_arm_mod
  use, intrinsic :: iso_c_binding, only: c_int, c_int32_t, c_int64_t, c_double, c_double_complex
  implicit none
  private
  public :: qa16_arm_sme_available, qa16_arm_edge_fields, qa16_arm_translate, qa16_arm_omegasdlp
  public :: qa16_arm_quaternion_factor, qa16_arm_quaternion_solve_adjoint, qa16_arm_quaternion_solve, &
       qa16_arm_compensated_residual
  public :: qa16_arm_build_matrix, qa16_arm_fit_trace3, qa16_arm_edge_gradients, qa16_arm_gemm
  public :: qa16_arm_sto_slpn_traces
  public :: qa16_arm_edge_harmonics, qa16_arm_dlp_edge_moments
  public :: qa16_arm_dlp_translate_edge, qa16_arm_dlp_edge_translate
  public :: qa16_arm_dlpn_translate_edge, qa16_arm_dlpn_backward
  public :: qa16_arm_dlpnn_translate_edge, qa16_arm_dlpnn_backward, qa16_arm_dlpnn_backward_grad
  public :: qa16_arm_sto_dlpn_translate_edge, qa16_arm_sto_dlpn_backward
  public :: qa16_arm_slpn_translate_edge
  public :: qa16_arm_slp_translate_edge, qa16_arm_slp_edge_translate
  public :: qa16_arm_quaternion_leaf, qa16_arm_pack_pair

  interface
    integer(c_int) function qa16_arm_sme_available() bind(C,name='qa16_arm_sme_available')
      import :: c_int
    end function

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

    integer(c_int) function qa16_arm_dlpnn_translate_edge(m,tx,nbd,edge_basis,a,la,mu,line,gas) &
         bind(C,name='qa16_arm_dlpnn_translate_edge')
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m, nbd
      real(c_double), intent(in) :: tx(*), edge_basis(*), a(*), la(*), mu(*)
      real(c_double), intent(out) :: line(*), gas(*)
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

    ! Batched translation for m >= 1 targets whose coefficients passed the range
    ! guard; slp=1 for the SLP translation, 0 for the DLP; gradient=1 for the
    ! DLP's with its target derivatives, at(4,153,0:3,m).
    subroutine qa16_arm_translate(m,tx,a,at,slp,gradient) bind(C,name='qa16_arm_translate')
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m
      integer(c_int), value :: slp, gradient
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

    subroutine qa16_arm_dlpnn_backward_grad(m,tx,moments,rows,gradient) bind(C,name='qa16_arm_dlpnn_backward_grad')
      import :: c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m
      real(c_double), intent(in) :: tx(*)
      complex(c_double_complex), intent(in) :: moments(*)
      real(c_double), intent(out) :: rows(*), gradient(*)
    end subroutine

    subroutine qa16_arm_sto_dlpn_backward(m,tx,normal,moments,rows,gradient) bind(C,name='qa16_arm_sto_dlpn_backward')
      import :: c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m
      real(c_double), intent(in) :: tx(*), normal(*)
      complex(c_double_complex), intent(in) :: moments(*)
      real(c_double), intent(out) :: rows(*), gradient(*)
    end subroutine

    ! quaternion_factor on NEON with the trailing update on SME or dgemm; -1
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

    ! quaternion_solve for nrhs right-hand sides on SME.
    subroutine qa16_arm_quaternion_solve(n,nrhs,lu,pivots,rhs) bind(C,name='qa16_arm_quaternion_solve')
      import :: c_int32_t, c_double
      integer(c_int32_t), value :: n, nrhs
      real(c_double), intent(in) :: lu(*)
      integer(c_int32_t), intent(in) :: pivots(*)
      real(c_double), intent(inout) :: rhs(*)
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

    ! C (=, +=, -=) A*B for mode 0, 1, -1: A(lda,K) column-major, B with row k
    ! at B(1+k*ldb), C(ldc,N) of doubles (complex C as its real pairs); each
    ! entry one FMA chain over k in order.
    subroutine qa16_arm_gemm(M,N,K,A,lda,B,ldb,C,ldc,mode) bind(C,name='qa16_arm_gemm')
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: M, N, K, lda, ldb, ldc
      integer(c_int), value :: mode
      real(c_double), intent(in) :: A(*), B(*)
      type(*), intent(inout) :: C(*)
    end subroutine

    subroutine qa16_arm_edge_gradients(nbd,sxbd,fbd) bind(C,name='qa16_arm_edge_gradients')
      import :: c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: nbd
      real(c_double), intent(in) :: sxbd(*)
      complex(c_double_complex), intent(out) :: fbd(*)
    end subroutine
  end interface
end module
