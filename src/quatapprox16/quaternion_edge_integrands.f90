module quaternion_edge_integrands_mod
  use, intrinsic :: iso_fortran_env, only: real64, int32, int64
  use local_expansion_translation_mod, only: qa16_solid_harmonics_r64, translate_batched
  use, intrinsic :: iso_c_binding, only: c_bool, c_int, c_int32_t, c_int64_t, c_double
#ifdef QUATAPPROX16_LINUX_X86
  use qa16_x86_mod, only: qa16_x86_edge_gradients, qa16_x86_harmonic_pack, qa16_x86_edge_fields, &
       qa16_x86_extreme, qa16_x86_translate, qa16_x86_dlp_translate_edge, qa16_x86_slp_translate_edge, &
       qa16_x86_slpn_translate_edge, qa16_x86_dlpn_translate_edge
  use qa16_x86_mod, only: qa16_x86_dlp_edge_moments, qa16_x86_dlpn_backward
  use qa16_x86_mod, only: qa16_x86_edge_harmonics, qa16_x86_dlp_edge_translate, qa16_x86_slp_edge_translate
#endif
#ifdef QUATAPPROX16_APPLE_ARM64
  use qa16_arm_mod, only: qa16_arm_sme_available, qa16_arm_edge_fields, qa16_arm_edge_gradients, qa16_arm_gemm
  use qa16_arm_mod, only: qa16_arm_edge_harmonics, qa16_arm_dlp_edge_moments
  use qa16_arm_mod, only: qa16_arm_dlp_translate_edge, qa16_arm_dlp_edge_translate
  use qa16_arm_mod, only: qa16_arm_dlpn_translate_edge
  use qa16_arm_mod, only: qa16_arm_slpn_translate_edge
  use qa16_arm_mod, only: qa16_arm_slp_translate_edge, qa16_arm_slp_edge_translate
#endif
  implicit none
  private
  public :: qa16_lap3ddlp_edge_integrand_r64, qa16_lap3ddlp_pack_edge_basis_r64, qa16_lap3ddlp_build_edge_gradients_r64
  public :: qa16_lap3dslp_edge_integrand_r64, qa16_lap3ddlpn_edge_integrand_r64, qa16_build_tc_chialpha_r64
  public :: qa16_lap3ddlp_translate_edge_integrand_r64, qa16_lap3ddlpn_translate_edge_integrand_r64
  public :: qa16_lap3dslp_translate_edge_integrand_r64, qa16_lap3dslpn_translate_edge_integrand_r64
  public :: qa16_lap3dsdlp_line_integrand_r64, qa16_lap3dslpn_line_r64, qa16_lap3ddlp_line_derivatives_r64
#ifdef QUATAPPROX16_APPLE_ARM64
  public :: qa16_sto3ddlpn_translate_edge_integrand_r64, qa16_sto3ddlpn_edge_translate_r64
#endif
#if defined(QUATAPPROX16_APPLE_ARM64) || defined(QUATAPPROX16_LINUX_X86)
  public :: qa16_lap3ddlp_edge_translate_r64, qa16_lap3dslp_edge_translate_r64
  public :: qa16_lap3ddlpn_edge_translate_r64
  public :: qa16_lap3d_line_basis_r64, qa16_lap3dsdlp_line_moments_r64, qa16_lap3ddlp_line_derivative_moments_r64
#endif

  integer, parameter :: nterms=16, nmodes=(nterms+1)**2, ncoeff=153, nhigher=ncoeff-3, gradient_width=2*nhigher
  integer(int32), parameter :: edge_width=3*gradient_width
  ! Real and imaginary parts of the order -l..0 harmonics of degrees 1:16.
  integer(int32), parameter :: value_width=2*(ncoeff-1)

  ! Supplied gradients use the regular solid-harmonic normalization and axis
  ! convention of qa16_solid_harmonics_r64, including its real order-zero modes.
  ! With g1(nbd,0:3,m), g3(nbd,0:3,m) and g_asvestas(0:3,m) it gives all four
  ! quaternion components (edge_integrand_packed0123).
  interface qa16_lap3ddlp_edge_integrand_r64
    module procedure edge_integrand_packed, edge_integrand_raw, edge_integrand_packed0123
  end interface

  ! After RRQ's build_tc_chialpha_r64, for the correction rows: the transposes
  ! of the edge integrands with their line weights (build_tc_chialpha), and of
  ! the DLPn's with the 1/R^5 weights as well (build_tc_chialpha_grad).
  interface qa16_build_tc_chialpha_r64
    module procedure build_tc_chialpha, build_tc_chialpha_grad
  end interface

  ! RRQ's degree-one gradients (Fx1, Fy1, Fz1) of the two packed rows.
  real(real64), parameter :: half_sqrt2_basis=sqrt(2.0_real64)/2.0_real64
  complex(real64), parameter :: linear_basis(3,2)=reshape([(0.0_real64,0.0_real64), &
       cmplx(-half_sqrt2_basis,0.0_real64,real64),cmplx(0.0_real64,half_sqrt2_basis,real64), &
       (1.0_real64,0.0_real64),(0.0_real64,0.0_real64),(0.0_real64,0.0_real64)],[3,2])

  ! Left products e_p*q, p=0:3, with e_0=1 and e_1:3 the units i, j, k:
  ! component c of e_p*q is left_sign(c,p)*q(left_index(c,p)).
  integer, parameter :: left_index(4,0:3)=reshape([1,2,3,4, 2,1,4,3, 3,4,1,2, 4,3,2,1],[4,4])
  real(real64), parameter :: left_sign(4,0:3)=reshape([1.0_real64,1.0_real64,1.0_real64,1.0_real64, &
       -1.0_real64,1.0_real64,-1.0_real64,1.0_real64, -1.0_real64,1.0_real64,1.0_real64,-1.0_real64, &
       -1.0_real64,-1.0_real64,1.0_real64,1.0_real64],[4,4])

  interface
    subroutine dgemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
      import :: int32, real64
      character(len=1), intent(in) :: transa, transb
      integer(int32), intent(in) :: m, n, k, lda, ldb, ldc
      real(real64), intent(in) :: alpha, beta, a(lda,*), b(ldb,*)
      real(real64), intent(inout) :: c(ldc,*)
    end subroutine

    integer(c_int) function qa16_lap_line_integrand(m,tx,nbd,sxbd,dsxbd,edge_basis,a,g1,gas,d) &
         bind(C,name='qa16_lap_line_integrand')
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m, nbd
      real(c_double), intent(in) :: tx(*), sxbd(*), dsxbd(*), edge_basis(*), a(*)
      real(c_double), intent(out) :: g1(*), gas(*)
      real(c_double), intent(in), optional :: d(*)
    end function

    integer(c_int) function qa16_slpn_line(m,tx,nbd,sxbd,dsxbd,edge_basis,a,w1,omega,grad) &
         bind(C,name='qa16_slpn_line')
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m, nbd
      real(c_double), intent(in) :: tx(*), sxbd(*), dsxbd(*), edge_basis(*), a(*), w1(*), omega(*)
      real(c_double), intent(out) :: grad(*)
    end function

    integer(c_int) function qa16_dlp_line_derivatives(m,tx,nbd,sxbd,dsxbd,edge_basis,a,order,w,omega, &
         gradomega,hessomega,values) bind(C,name='qa16_dlp_line_derivatives')
      import :: c_int, c_int32_t, c_int64_t, c_double
      integer(c_int64_t), value :: m, nbd
      integer(c_int32_t), value :: order
      real(c_double), intent(in) :: tx(*), sxbd(*), dsxbd(*), edge_basis(*), a(*), w(*), omega(*), gradomega(*)
      real(c_double), intent(in), optional :: hessomega(*)
      real(c_double), intent(out) :: values(*)
    end function
  end interface

contains

  ! Scalar forward DLP in the local patch frame. Translate degrees 1:4
  ! explicitly and contract degrees 5:16 once per fit against the edge basis.
  ! translation_work is scratch only. Optional f0 holds the combined field.
  subroutine qa16_lap3ddlp_translate_edge_integrand_r64(m, tx, nbd, sxbd, dsxbd, edge_basis, a, &
       g1, g3, g_asvestas, translation_work, f0)
    integer(int64), intent(in) :: m, nbd
    real(real64), intent(in) :: tx(3,m), sxbd(3,nbd), dsxbd(3,nbd), edge_basis(nbd,edge_width), a(4,136)
    real(real64), intent(out) :: g1(nbd,m), g3(nbd,m), g_asvestas(m)
    complex(real64), intent(out) :: translation_work(4,ncoeff,m)
    real(real64), intent(out), optional :: f0(nbd,3,m)

    if (m <= 0) return
#ifdef QUATAPPROX16_APPLE_ARM64
    if (qa16_arm_dlp_translate_edge(m,tx,nbd,sxbd,dsxbd,edge_basis,a,g1,g3,g_asvestas,translation_work,f0) /= 0) &
      error stop 'quatapprox16: cannot allocate DLP edge workspace'
#elif defined(QUATAPPROX16_LINUX_X86)
    if (qa16_x86_dlp_translate_edge(m,tx,nbd,sxbd,dsxbd,edge_basis,a,g1,g3,g_asvestas,translation_work,f0) /= 0) &
      error stop 'quatapprox16: cannot allocate DLP edge workspace'
#else
    call edge_integrand_packed(m,tx,nbd,sxbd,dsxbd,edge_basis,translation_work,g1,g3,g_asvestas,f0,a)
#endif
  end subroutine

  ! Scalar DLP, or SLP with its first fit d, as one integrand g1 for the 1/R
  ! weights. The 1/R^3 term is integrated by parts, so the edges must form a
  ! closed curve. nbd must be a multiple of four.
  subroutine qa16_lap3dsdlp_line_integrand_r64(m, tx, nbd, sxbd, dsxbd, edge_basis, a, g1, g_asvestas, d)
    integer(int64), intent(in) :: m, nbd
    real(real64), intent(in) :: tx(3,m), sxbd(3,nbd), dsxbd(3,nbd), edge_basis(nbd,edge_width), a(4,136)
    real(real64), intent(out) :: g1(nbd,m), g_asvestas(m)
    real(real64), intent(in), optional :: d(4,136)

    if (qa16_lap_line_integrand(m,tx,nbd,sxbd,dsxbd,edge_basis,a,g1,g_asvestas,d) /= 0) &
      error stop 'quatapprox16: invalid edge size or no memory for the line integrand'
  end subroutine

  ! SLPn in the local frame from the 1/R weights w1 alone, before the factor
  ! 1/(4*pi). The edges must close, as for qa16_lap3dsdlp_line_integrand_r64.
  subroutine qa16_lap3dslpn_line_r64(m, tx, nbd, sxbd, dsxbd, edge_basis, a, w1, omega, grad)
    integer(int64), intent(in) :: m, nbd
    real(real64), intent(in) :: tx(3,m), sxbd(3,nbd), dsxbd(3,nbd), edge_basis(nbd,edge_width), a(4,136)
    real(real64), intent(in) :: w1(nbd,m), omega(m)
    real(real64), intent(out) :: grad(3,m)

    if (qa16_slpn_line(m,tx,nbd,sxbd,dsxbd,edge_basis,a,w1,omega,grad) /= 0) &
      error stop 'quatapprox16: invalid edge size or no memory for the SLPn line integral'
  end subroutine

  ! Gradient (order=1) or Hessian (order=2, xx xy xz yy yz zz) of the scalar
  ! DLP in the local frame, before the factor -1/(4*pi). w and the solid-angle
  ! derivatives come from linepot16_lap3ddlp_line_weights_r64.
  subroutine qa16_lap3ddlp_line_derivatives_r64(m, tx, nbd, sxbd, dsxbd, edge_basis, a, order, w, omega, &
                                                gradomega, values, hessomega)
    integer(int64), intent(in) :: m, nbd
    integer, intent(in) :: order
    real(real64), intent(in) :: tx(3,m), sxbd(3,nbd), dsxbd(3,nbd), edge_basis(nbd,edge_width), a(4,136)
    real(real64), intent(in) :: w(nbd,6*order-2,m), omega(m), gradomega(3,m)
    real(real64), intent(out) :: values(3*order,m)
    real(real64), intent(in), optional :: hessomega(6,m)

    if (order == 2 .and. .not.present(hessomega)) error stop 'quatapprox16: DLPnn needs the solid-angle Hessian'
    if (qa16_dlp_line_derivatives(m,tx,nbd,sxbd,dsxbd,edge_basis,a,int(order,int32),w,omega, &
                                  gradomega,hessomega,values) /= 0) &
      error stop 'quatapprox16: invalid edge size or no memory for the DLP derivatives'
  end subroutine

  ! Two-pass DLPn in the local patch frame. Return the same fields as
  ! qa16_lap3ddlpn_edge_integrand_r64. Optional ssq_sum contracts the root corrections
  ! while the derivative maps are live. f0 remains available for the original callers.
  subroutine qa16_lap3ddlpn_translate_edge_integrand_r64(m, tx, nbd, sxbd, dsxbd, edge_basis, a, &
       g1, g3, g5, g_asvestas, translation_work, f0, ssq_id, ssq_weights, ssq_linear, ssq_sum)
    integer(int64), intent(in) :: m, nbd
    real(real64), intent(in) :: tx(3,m), sxbd(3,nbd), dsxbd(3,nbd), edge_basis(nbd,edge_width), a(4,136)
    real(real64), intent(out) :: g1(nbd,3,m), g3(nbd,3,m), g5(nbd,3,m), g_asvestas(0:3,m)
    real(real64), intent(out), optional :: f0(nbd,3,m), ssq_sum(3,m)
    integer(int64), intent(in), optional :: ssq_id(3,m)
    real(real64), intent(in), optional :: ssq_weights(nbd/3,3,0:3,*), ssq_linear(3,3,m)
    complex(real64), intent(out) :: translation_work(4,ncoeff,m)

    if (m <= 0) return
    if ((present(ssq_sum).neqv.present(ssq_id)).or.(present(ssq_sum).neqv.present(ssq_weights)).or. &
        (present(ssq_sum).neqv.present(ssq_linear))) error stop 'quatapprox16: incomplete DLPn SSQ correction'
#ifdef QUATAPPROX16_APPLE_ARM64
    if (qa16_arm_dlpn_translate_edge(m,tx,nbd,sxbd,dsxbd,edge_basis,a,g1,g3,g5,g_asvestas,translation_work,f0, &
         ssq_id,ssq_weights,ssq_linear,ssq_sum) /= 0) &
      error stop 'quatapprox16: cannot allocate DLPn edge workspace'
#elif defined(QUATAPPROX16_LINUX_X86)
    if (qa16_x86_dlpn_translate_edge(m,tx,nbd,sxbd,dsxbd,edge_basis,a,g1,g3,g5,g_asvestas,translation_work,f0, &
         ssq_id,ssq_weights,ssq_linear,ssq_sum) /= 0) &
      error stop 'quatapprox16: cannot allocate DLPn edge workspace'
#else
    block
      real(real64), allocatable :: field(:,:,:)
      allocate(field(nbd,3,m))
      call qa16_lap3ddlpn_edge_integrand_r64(m,tx,nbd,sxbd,dsxbd,edge_basis,g1=g1,g3=g3,g5=g5,g_asvestas=g_asvestas, &
           f0=field,ssq_id=ssq_id,ssq_weights=ssq_weights,ssq_linear=ssq_linear,ssq_sum=ssq_sum,density=a)
      if (present(f0)) f0=field
    end block
#endif
  end subroutine

  ! Forward SLPn in the local patch frame. Translate degrees 1:4 explicitly
  ! and project degrees 5:16 once per fit onto the four independent fields.
  ! Keep the same component order and optional f0 as edge_integrand_packed0123.
  subroutine qa16_lap3dslpn_translate_edge_integrand_r64(m, tx, nbd, sxbd, dsxbd, edge_basis, a, &
       g1, g3, g_asvestas, translation_work, f0)
    integer(int64), intent(in) :: m, nbd
    real(real64), intent(in) :: tx(3,m), sxbd(3,nbd), dsxbd(3,nbd), edge_basis(nbd,edge_width), a(4,136)
    real(real64), intent(out) :: g1(nbd,0:3,m), g3(nbd,0:3,m), g_asvestas(0:3,m)
    complex(real64), intent(out) :: translation_work(4,ncoeff,m)
    real(real64), intent(out), optional :: f0(nbd,4,m)

    if (m <= 0) return
#ifdef QUATAPPROX16_APPLE_ARM64
    if (qa16_arm_slpn_translate_edge(m,tx,nbd,sxbd,dsxbd,edge_basis,a,g1,g3,g_asvestas,translation_work,f0) /= 0) &
      error stop 'quatapprox16: cannot allocate SLPn edge workspace'
#elif defined(QUATAPPROX16_LINUX_X86)
    if (qa16_x86_slpn_translate_edge(m,tx,nbd,sxbd,dsxbd,edge_basis,a,g1,g3,g_asvestas,translation_work,f0) /= 0) &
      error stop 'quatapprox16: cannot allocate SLPn edge workspace'
#else
    block
      real(real64), allocatable :: field(:,:,:), linear(:,:,:)
      real(real64) :: r(3), tangent(3), b(3), rinv
      integer(int64) :: i,j
      allocate(field(nbd,4,m),linear(3,0:3,m))
      call contract_harmonic_field(m,nbd,edge_basis,field=field,fields=4,tx=tx,density=a,order=0,linear=linear,gas=g_asvestas)
      if (present(f0)) f0=field
      do j=1,m
        do i=1,nbd
          r=sxbd(:,i)-tx(:,j)
          tangent=dsxbd(:,i)
          rinv=1/sqrt(dot_product(r,r))
          b=r*dot_product(r,tangent)-tangent*dot_product(r,r)
          g1(i,:,j)=rinv*matmul(tangent,linear(:,:,j))
          associate (f=>field(i,:,j))
            g3(i,:,j)=rinv**3*matmul(b,reshape([f(:3),f(4),-f(3),f(2),f(3),f(4),-f(1),-f(2),f(1),f(4)],[3,4]))
          end associate
        end do
      end do
    end block
#endif
  end subroutine

  ! The SLP fits d to the normal density and g to -F d. Translate both
  ! together and return a single set of integrands. On K3 edges the
  ! caller interpolates f0 = grad(g) - value(d) at the complex root.
  subroutine qa16_lap3dslp_translate_edge_integrand_r64(m, tx, nbd, sxbd, dsxbd, edge_basis, edge_values, d, g, &
       g1, g3, g_asvestas, translation_work, f0)
    integer(int64), intent(in) :: m, nbd
    real(real64), intent(in) :: tx(3,m), sxbd(3,nbd), dsxbd(3,nbd), edge_basis(nbd,edge_width)
    real(real64), intent(in) :: edge_values(nbd,value_width), d(4,136), g(4,136)
    real(real64), intent(out) :: g1(nbd,m), g3(nbd,m), g_asvestas(m)
    complex(real64), intent(out) :: translation_work(4,ncoeff,m)
    real(real64), intent(out), optional :: f0(nbd,3,m)

    if (m <= 0) return
#ifdef QUATAPPROX16_APPLE_ARM64
    if (qa16_arm_slp_translate_edge(m,tx,nbd,sxbd,dsxbd,edge_basis,edge_values,d,g, &
         g1,g3,g_asvestas,translation_work,f0) /= 0) error stop 'quatapprox16: cannot allocate SLP edge workspace'
#elif defined(QUATAPPROX16_LINUX_X86)
    if (qa16_x86_slp_translate_edge(m,tx,nbd,sxbd,dsxbd,edge_basis,edge_values,d,g, &
         g1,g3,g_asvestas,translation_work,f0) /= 0) error stop 'quatapprox16: cannot allocate SLP edge workspace'
#else
    block
      real(real64), allocatable :: d1(:,:), d3(:,:), gas(:)
      allocate(d1(nbd,m),d3(nbd,m),gas(m))
      call qa16_lap3ddlp_translate_edge_integrand_r64(m,tx,nbd,sxbd,dsxbd,edge_basis,g,g1,g3,g_asvestas,translation_work,f0)
      call qa16_lap3dslp_edge_integrand_r64(m,tx,nbd,sxbd,dsxbd,edge_basis,edge_values,translation_work,d1,d3,gas,f0,d)
      g1=g1+d1
      g3=g3+d3
      g_asvestas=g_asvestas+gas
    end block
#endif
  end subroutine

  subroutine qa16_lap3ddlp_build_edge_gradients_r64(nbd, sxbd, fbd)
    integer(int64), intent(in) :: nbd
    real(real64), intent(in) :: sxbd(3,nbd)
    complex(real64), intent(out) :: fbd(3,ncoeff,nbd)
    complex(real64), allocatable :: f(:,:), df(:,:,:)
    integer :: l, mode, first

#ifdef QUATAPPROX16_APPLE_ARM64
    ! The same recurrence for orders -l..0 only, written in place.
    if (nbd > 0) call qa16_arm_edge_gradients(nbd,sxbd,fbd)
    return
#elif defined(QUATAPPROX16_LINUX_X86)
    if (nbd > 0) call qa16_x86_edge_gradients(nbd,sxbd,fbd)
    return
#endif
    allocate(f(nmodes,nbd),df(3,nmodes,nbd))
    call qa16_solid_harmonics_r64(nbd,sxbd,f,df)
    do l=0,nterms
      ! Copy the contiguous nonpositive-order modes for each degree.
      mode=l*l+1
      first=l*(l+1)/2+1
      fbd(:,first:first+l,:)=df(:,mode:mode+l,:)
    end do
  end subroutine

  subroutine qa16_lap3ddlp_pack_edge_basis_r64(nbd, fbd, edge_basis)
    integer(int64), intent(in) :: nbd
    complex(real64), intent(in) :: fbd(3,ncoeff,nbd)
    real(real64), intent(out) :: edge_basis(nbd,edge_width)
    integer :: component, mode, start

    do component=1,3
      start=(component-1)*gradient_width
      do mode=1,nhigher
        edge_basis(:,start+mode)=real(fbd(component,mode+3,:),real64)
        edge_basis(:,start+nhigher+mode)=aimag(fbd(component,mode+3,:))
      end do
    end do
  end subroutine

  subroutine edge_integrand_raw(m, tx, nbd, sxbd, dsxbd, fbd, at, g1, g3, g_asvestas)
    integer(int64), intent(in) :: m, nbd
    real(real64), intent(in) :: tx(3,m), sxbd(3,nbd), dsxbd(3,nbd)
    complex(real64), intent(in) :: fbd(3,ncoeff,nbd), at(4,ncoeff,m)
    real(real64), intent(out) :: g1(nbd,m), g3(nbd,m), g_asvestas(m)
    real(real64), allocatable :: edge_basis(:,:)

    if (m <= 0) return
    allocate(edge_basis(nbd,edge_width))
    call qa16_lap3ddlp_pack_edge_basis_r64(nbd,fbd,edge_basis)
    call edge_integrand_packed(m,tx,nbd,sxbd,dsxbd,edge_basis,at,g1,g3,g_asvestas)
  end subroutine

  ! Contract the RRQ packed edge gradients with translated coefficients.
  ! dsxbd is dy/dt on the base GL nodes in the RRQ local frame.
  ! Optional f0 returns the three field columns before contraction with b/R^3.
  subroutine edge_integrand_packed(m, tx, nbd, sxbd, dsxbd, edge_basis, at, g1, g3, g_asvestas, f0, density)
    integer(int64), intent(in) :: m, nbd
    real(real64), intent(in), optional :: density(4,136)
    real(real64), intent(in) :: tx(3,m), sxbd(3,nbd), dsxbd(3,nbd)
    real(real64), intent(in) :: edge_basis(nbd,edge_width)
    complex(real64), intent(in) :: at(4,ncoeff,m)
    real(real64), intent(out) :: g1(nbd,m), g3(nbd,m), g_asvestas(m)
    real(real64), intent(out), optional :: f0(nbd,3,m)
    real(real64), parameter :: half_sqrt2=sqrt(2.0_real64)/2.0_real64
    complex(real64), parameter :: zero=(0.0_real64,0.0_real64), one=(1.0_real64,0.0_real64)
    complex(real64), parameter :: linear_basis(3,2)=reshape([ &
         zero,cmplx(-half_sqrt2,0.0_real64,real64),cmplx(0.0_real64,half_sqrt2,real64),one,zero,zero],[3,2])
    complex(real64) :: q(4)
    real(real64), allocatable :: field(:,:), linear(:,:)
    real(real64) :: linear_field(3), r(3), tangent(3), g(3), rinv
    real(real64) :: xx, yy, zz, xy, xz, yz
    integer(int64) :: i, j
    integer :: k
    integer(int32) :: rows, columns

    if (m <= 0) return
    if (m > int(huge(columns),int64)/3 .or. nbd > huge(rows)) error stop 'quatapprox16: BLAS dimensions'
    allocate(linear(3,m))
    if (present(density)) then
      allocate(field(nbd,3*m))
      call contract_harmonic_field(m,nbd,edge_basis,field=field,fields=3,tx=tx,density=density,order=0, &
           linear=linear,gas=g_asvestas)
    else
      do j=1,m
        linear(:,j)=0.0_real64
        g_asvestas(j)=0.0_real64
        ! RRQ replaces the two packed degree-one moments with w1 and Asvestas terms.
        do k=1,2
          q=conjg(at(:,k+1,j))
          linear(:,j)=linear(:,j)+edge_field(q,linear_basis(:,k))
          g_asvestas(j)=g_asvestas(j)+real(sum(q(2:4)*linear_basis(:,k)),real64)
        end do
      end do
#ifdef QUATAPPROX16_APPLE_ARM64
      ! The Apple backend contracts on SME, NEON (GL16/24) or dgemm.
      ! Extreme input ranges keep the direct path below.
      if (nbd > 0) then
        if (qa16_arm_edge_fields(m,tx,nbd,sxbd,dsxbd,edge_basis,at,linear,g1,g3,1_int64,f0=f0) == 0) return
      end if
#endif
      if (nbd > 0) then
        rows=int(nbd,int32)
        columns=int(3*m,int32)
        allocate(field(rows,columns))
        ! The sparse derivative transform multiplies coefficients before field
        ! evaluation. Preserve the direct order near the limits of real64.
        if (needs_direct_field(m,nbd,at,edge_basis)) then
          call contract_direct_field(m,nbd,edge_basis,at,field)
        else
          call contract_harmonic_field(m,nbd,edge_basis,at,field,3)
        end if
      end if
    end if
    if (nbd>0.and.present(f0)) then
      do j=1,m
        do k=1,3
          f0(:,k,j)=field(:,(k-1)*m+j)
        end do
      end do
    end if

#ifdef QUATAPPROX16_LINUX_X86
    if (nbd > 0) then
      call qa16_x86_edge_fields(m,nbd,1_int64,tx,sxbd,dsxbd,field,linear,g1,g3)
      return
    end if
#endif
    do j=1,m
      linear_field=linear(:,j)
      do i=1,nbd
        r=sxbd(:,i)-tx(:,j)
        tangent=dsxbd(:,i)
        xx=r(1)*r(1)
        yy=r(2)*r(2)
        zz=r(3)*r(3)
        xy=r(1)*r(2)
        xz=r(1)*r(3)
        yz=r(2)*r(3)
        rinv=1.0_real64/sqrt(xx+yy+zz)
        g1(i,j)=rinv*dot_product(tangent,linear_field)

        ! ((r r^T) - |r|^2 I) times the boundary tangent, as in Ialpha assembly.
        g(1)=-(yy+zz)*tangent(1)+xy*tangent(2)+xz*tangent(3)
        g(2)=xy*tangent(1)-(xx+zz)*tangent(2)+yz*tangent(3)
        g(3)=xz*tangent(1)+yz*tangent(2)-(xx+yy)*tangent(3)
        g3(i,j)=rinv*rinv*rinv*(g(1)*field(i,j)+g(2)*field(i,m+j)+g(3)*field(i,2*m+j))
      end do
    end do
  end subroutine

  ! The four quaternion components of the moments, rrq-master's Ialpha0..3
  ! (line3tcslmIalpha0123v2f): component p of g1, g3 and g_asvestas is
  ! edge_integrand_packed's integrand of e_p*at, so component 0 is the DLP's.
  ! Combined with w1, w3 and the solid angle as the DLP's, they are the
  ! components of the quaternion moment sum of the coefficients a that at
  ! translates; the translation conjugates a, so the right products a*conjg(e_p)
  ! of rrq-master's Lap3dSLPn_closepanelslmssqv3 are left products here.
  ! Optional f0 returns the four independent field columns before contraction
  ! with b/R^3. If f0=(a,b,c,d), the vector parts use (d,-c,b), (c,d,-a)
  ! and (-b,a,d). This lets the SLP gradient interpolate the fields at a swap root.
  subroutine edge_integrand_packed0123(m, tx, nbd, sxbd, dsxbd, edge_basis, at, g1, g3, g_asvestas, f0)
    integer(int64), intent(in) :: m, nbd
    real(real64), intent(in) :: tx(3,m), sxbd(3,nbd), dsxbd(3,nbd)
    real(real64), intent(in) :: edge_basis(nbd,edge_width)
    complex(real64), intent(in) :: at(4,ncoeff,m)
    real(real64), intent(out) :: g1(nbd,0:3,m), g3(nbd,0:3,m), g_asvestas(0:3,m)
    real(real64), intent(out), optional :: f0(nbd,4,m)
    real(real64), parameter :: half_sqrt2=sqrt(2.0_real64)/2.0_real64
    complex(real64), parameter :: zero=(0.0_real64,0.0_real64), one=(1.0_real64,0.0_real64)
    complex(real64), parameter :: linear_basis(3,2)=reshape([ &
         zero,cmplx(-half_sqrt2,0.0_real64,real64),cmplx(0.0_real64,half_sqrt2,real64),one,zero,zero],[3,2])
    ! Targets per contraction, each with four coefficient sets.
    integer(int64), parameter :: chunk_size=64
    complex(real64) :: q(4)
    complex(real64), allocatable :: products(:,:,:)
    real(real64), allocatable :: field(:,:), linear(:,:,:)
    real(real64) :: r(3), tangent(3), g(3), rinv
    real(real64) :: xx, yy, zz, xy, xz, yz
    integer(int64) :: i, j, chunk_start, count, column
    integer :: k, p
    logical :: direct

    if (m <= 0) return
    if (m > int(huge(1_int32),int64)/12 .or. nbd > huge(1_int32)) error stop 'quatapprox16: BLAS dimensions'
    allocate(linear(3,0:3,m))
    do j=1,m
      do p=0,3
        linear(:,p,j)=0.0_real64
        g_asvestas(p,j)=0.0_real64
        do k=1,2
          q=conjg(at(:,k+1,j))
          q=left_sign(:,p)*q(left_index(:,p))
          linear(:,p,j)=linear(:,p,j)+edge_field(q,linear_basis(:,k))
          g_asvestas(p,j)=g_asvestas(p,j)+real(sum(q(2:4)*linear_basis(:,k)),real64)
        end do
      end do
    end do
#ifdef QUATAPPROX16_APPLE_ARM64
    if (nbd > 0) then
      if (qa16_arm_edge_fields(m,tx,nbd,sxbd,dsxbd,edge_basis,at,linear,g1,g3,4_int64,f0=f0) == 0) return
    end if
#endif
    if (nbd == 0) return
    ! The left products keep the magnitudes, so the batch takes one path, as
    ! edge_integrand_packed's.
    direct=needs_direct_field(m,nbd,at,edge_basis)
#ifdef QUATAPPROX16_LINUX_X86
    if (.not.direct) then
      ! One projection per independent field. DGEMM writes the swap fields
      ! in place. Without swaps only the current chunk needs storage.
      if (.not.present(f0)) allocate(field(nbd,4*min(m,chunk_size)))
      do chunk_start=1,m,chunk_size
        count=min(chunk_size,m-chunk_start+1)
        if (present(f0)) then
          call project_four(f0(1,1,chunk_start))
        else
          call project_four(field)
        end if
      end do
      return
    end if
#endif
    allocate(products(4,ncoeff,4*min(m,chunk_size)),field(nbd,12*min(m,chunk_size)))
    do chunk_start=1,m,chunk_size
      count=min(chunk_size,m-chunk_start+1)
      ! Column 4*(j-1)+p+1 holds e_p times the coefficients of target j.
      do j=1,count
        do p=0,3
          do k=1,ncoeff
            products(:,k,4*(j-1)+p+1)=left_sign(:,p)*at(left_index(:,p),k,chunk_start+j-1)
          end do
        end do
      end do
      if (direct) then
        call contract_direct_field(4*count,nbd,edge_basis,products,field)
      else
        call contract_harmonic_field(4*count,nbd,edge_basis,products,field,3)
      end if
      do j=1,count
        if (present(f0)) then
          column=4*(j-1)+1
          do k=1,3
            f0(:,k,chunk_start+j-1)=field(:,4*count*(k-1)+column)
          end do
          f0(:,4,chunk_start+j-1)=field(:,column+1)
        end if
        do i=1,nbd
          r=sxbd(:,i)-tx(:,chunk_start+j-1)
          tangent=dsxbd(:,i)
          xx=r(1)*r(1)
          yy=r(2)*r(2)
          zz=r(3)*r(3)
          xy=r(1)*r(2)
          xz=r(1)*r(3)
          yz=r(2)*r(3)
          rinv=1.0_real64/sqrt(xx+yy+zz)
          g(1)=-(yy+zz)*tangent(1)+xy*tangent(2)+xz*tangent(3)
          g(2)=xy*tangent(1)-(xx+zz)*tangent(2)+yz*tangent(3)
          g(3)=xz*tangent(1)+yz*tangent(2)-(xx+yy)*tangent(3)
          do p=0,3
            column=4*(j-1)+p+1
            g1(i,p,chunk_start+j-1)=rinv*dot_product(tangent,linear(:,p,chunk_start+j-1))
            g3(i,p,chunk_start+j-1)=rinv*rinv*rinv*(g(1)*field(i,column)+g(2)*field(i,4*count+column) &
                 +g(3)*field(i,8*count+column))
          end do
        end do
      end do
    end do
#ifdef QUATAPPROX16_LINUX_X86
  contains
    subroutine project_four(projected)
      real(real64), intent(out) :: projected(nbd,4,count)
      call contract_harmonic_field(count,nbd,edge_basis,at(1,1,chunk_start),projected,4)
      call qa16_x86_edge_fields(count,nbd,4_int64,tx(1,chunk_start),sxbd,dsxbd,projected,linear(1,0,chunk_start), &
           g1(1,0,chunk_start),g3(1,0,chunk_start))
    end subroutine
#endif
  end subroutine

  ! The SLP moments of rrq-master's line3tcslmIalphaIchi0123v3npf (Ichi0..3),
  ! for coefficients at from qa16_lap3dslp_translate_r64. With a=(y-x) x dy,
  ! b=((y-x)(y-x)^T-|y-x|^2 I) dy and q=conjg(at),
  !   g1 = (a.(sum Re(q0 grad F + qv x grad F)) - dy.Re(at_v(1)))/R,
  !   g3 = -b.(sum Re(qv F))/R^3,   g_asvestas = Re(at_0(1)),
  ! summed over the degree 1:16 rows; the degree-zero row takes the solid angle
  ! and w1 in place of its moments, as RRQ. edge_values holds the edge values
  ! of those rows' harmonics, real parts first, as edge_basis their gradients.
  subroutine qa16_lap3dslp_edge_integrand_r64(m, tx, nbd, sxbd, dsxbd, edge_basis, edge_values, at, g1, g3, g_asvestas, &
       dlp_f0, density)
    integer(int64), intent(in) :: m, nbd
    real(real64), intent(in), optional :: density(4,136)
    real(real64), intent(in) :: tx(3,m), sxbd(3,nbd), dsxbd(3,nbd)
    real(real64), intent(in) :: edge_basis(nbd,edge_width), edge_values(nbd,value_width)
    complex(real64), intent(in) :: at(4,ncoeff,m)
    real(real64), intent(out) :: g1(nbd,m), g3(nbd,m), g_asvestas(m)
    real(real64), intent(inout), optional :: dlp_f0(nbd,3,m)
    real(real64), parameter :: half_sqrt2=sqrt(2.0_real64)/2.0_real64
    complex(real64), parameter :: zero=(0.0_real64,0.0_real64), one=(1.0_real64,0.0_real64)
    complex(real64), parameter :: linear_basis(3,2)=reshape([ &
         zero,cmplx(-half_sqrt2,0.0_real64,real64),cmplx(0.0_real64,half_sqrt2,real64),one,zero,zero],[3,2])
    real(real64), allocatable :: field(:,:), phi(:,:), coefficients(:,:), linear(:,:), constant(:,:)
    real(real64) :: r(3), tangent(3), a(3), g(3), rinv
    real(real64) :: xx, yy, zz, xy, xz, yz
    integer(int64) :: i, j
    integer :: k
    integer(int32) :: rows, columns

    if (m <= 0) return
    if (m > int(huge(columns),int64)/3 .or. nbd > huge(rows)) error stop 'quatapprox16: BLAS dimensions'
    allocate(linear(3,m),constant(3,m))
    if (present(density)) then
      allocate(field(nbd,3*m),phi(nbd,3*m))
      call contract_harmonic_field(m,nbd,edge_basis,field=field,fields=3,tx=tx,density=density,order=0, &
           linear=linear,gas=g_asvestas,edge_values=edge_values,phi=phi,constant=constant)
    else
      do j=1,m
        ! The degree-one gradients are constant.
        linear(:,j)=0.0_real64
        do k=1,2
          linear(:,j)=linear(:,j)+edge_field(conjg(at(:,k+1,j)),linear_basis(:,k))
        end do
        constant(:,j)=real(at(2:4,1,j),real64)
        g_asvestas(j)=real(at(1,1,j),real64)
      end do
#ifdef QUATAPPROX16_APPLE_ARM64
      ! The DLP's reduced contraction on NEON and SME or dgemm, with the value
      ! product and the SLP edge terms; it declines extreme input ranges, which
      ! keep the path below.
      if (nbd > 0 .and. .not.present(dlp_f0)) then
        if (qa16_arm_edge_fields(m,tx,nbd,sxbd,dsxbd,edge_basis,at,linear,g1,g3,1_int64,edge_values,constant) == 0) return
      end if
#endif
      if (nbd > 0) then
        rows=int(nbd,int32)
        columns=int(3*m,int32)
        allocate(field(rows,columns),phi(rows,columns),coefficients(value_width,columns))
        if (needs_direct_field(m,nbd,at,edge_basis)) then
          call contract_direct_field(m,nbd,edge_basis,at,field)
        else
          call contract_harmonic_field(m,nbd,edge_basis,at,field,3)
        end if
        do k=1,3
          do j=1,m
            coefficients(:ncoeff-1,(k-1)*m+j)=real(at(k+1,2:,j),real64)
            coefficients(ncoeff:,(k-1)*m+j)=aimag(at(k+1,2:,j))
          end do
        end do
        call dgemm('N','N',rows,columns,value_width,1.0_real64,edge_values,rows,coefficients,value_width,0.0_real64,phi,rows)
      end if
    end if
    if (nbd>0) then
      ! At a swap root the SLP uses grad(g) - value(d).
      if (present(dlp_f0)) then
        do k=1,3
          dlp_f0(:,k,:)=dlp_f0(:,k,:)-phi(:,(k-1)*m+1:k*m)
        end do
      end if
    end if

#ifdef QUATAPPROX16_LINUX_X86
    if (nbd > 0) then
      call qa16_x86_edge_fields(m,nbd,1_int64,tx,sxbd,dsxbd,field,linear,g1,g3,phi,constant)
      return
    end if
#endif
    do j=1,m
      do i=1,nbd
        r=sxbd(:,i)-tx(:,j)
        tangent=dsxbd(:,i)
        xx=r(1)*r(1)
        yy=r(2)*r(2)
        zz=r(3)*r(3)
        xy=r(1)*r(2)
        xz=r(1)*r(3)
        yz=r(2)*r(3)
        rinv=1.0_real64/sqrt(xx+yy+zz)
        a(1)=r(2)*tangent(3)-r(3)*tangent(2)
        a(2)=r(3)*tangent(1)-r(1)*tangent(3)
        a(3)=r(1)*tangent(2)-r(2)*tangent(1)
        g1(i,j)=rinv*(a(1)*(field(i,j)+linear(1,j))+a(2)*(field(i,m+j)+linear(2,j))+a(3)*(field(i,2*m+j)+linear(3,j)) &
             -dot_product(tangent,constant(:,j)))
        g(1)=-(yy+zz)*tangent(1)+xy*tangent(2)+xz*tangent(3)
        g(2)=xy*tangent(1)-(xx+zz)*tangent(2)+yz*tangent(3)
        g(3)=xz*tangent(1)+yz*tangent(2)-(xx+yy)*tangent(3)
        g3(i,j)=-rinv*rinv*rinv*(g(1)*phi(i,j)+g(2)*phi(i,m+j)+g(3)*phi(i,2*m+j))
      end do
    end do
  end subroutine

  ! line3tcslmOmega0123gradv3f: the target gradient of the DLP integrands, for
  ! coefficients at from qa16_lap3ddlpn_translate_r64. Component c of g1, g3 and
  ! g5 takes the 1/R, 1/R^3 and 1/R^5 line weights,
  !   d/dx_c (sum g1*w1 + sum g3*w3 + gas*Omega) = sum g1(:,c)*w1 + sum g3(:,c)*w3
  !        + sum g5(:,c)*w5 + g_asvestas(c)*Omega + g_asvestas(0)*dOmega/dx_c,
  ! where g_asvestas(0,:) is the DLP's gas. With r=y-x, t=dy, b=(r r^T-|r|^2 I) t,
  ! L and F the DLP's degree-one and higher fields of at(:,:,0,:), and L_c, F_c
  ! those of the derivative at(:,:,c,:),
  !   g1(:,c) = t.L_c/R,
  !   g3(:,c) = (b.F_c + r_c t.L - F(c) r.t - t(c) r.F + 2 r_c t.F)/R^3,
  !   g5(:,c) = 3 r_c b.F/R^5.
  ! f0(:,:,j) is F at the edge nodes: where the 1/R^5 weights come from a
  ! singularity swap, the caller divides the swap's factor out of g5's
  ! numerator and needs F at the swap's root.
  subroutine qa16_lap3ddlpn_edge_integrand_r64(m, tx, nbd, sxbd, dsxbd, edge_basis, at, g1, g3, g5, g_asvestas, f0, &
       ssq_id, ssq_weights, ssq_linear, ssq_sum, density)
    integer(int64), intent(in) :: m, nbd
    real(real64), intent(in), optional :: density(4,136)
    real(real64), intent(in) :: tx(3,m), sxbd(3,nbd), dsxbd(3,nbd)
    real(real64), intent(in) :: edge_basis(nbd,edge_width)
    complex(real64), intent(in), optional :: at(4,ncoeff,0:3,m)
    real(real64), intent(out) :: g1(nbd,3,m), g3(nbd,3,m), g5(nbd,3,m), g_asvestas(0:3,m), f0(nbd,3,m)
    integer(int64), intent(in), optional :: ssq_id(3,m)
    real(real64), intent(in), optional :: ssq_weights(nbd/3,3,0:3,*), ssq_linear(3,3,m)
    real(real64), intent(out), optional :: ssq_sum(3,m)
    real(real64), parameter :: half_sqrt2=sqrt(2.0_real64)/2.0_real64
    complex(real64), parameter :: zero=(0.0_real64,0.0_real64), one=(1.0_real64,0.0_real64)
    complex(real64), parameter :: linear_basis(3,2)=reshape([ &
         zero,cmplx(-half_sqrt2,0.0_real64,real64),cmplx(0.0_real64,half_sqrt2,real64),one,zero,zero],[3,2])
    ! The fused path already receives one target batch from the caller.
    integer(int64) :: chunk_size
    complex(real64) :: q(4)
    real(real64), allocatable :: field(:,:), linear(:,:,:)
    real(real64) :: r(3), tangent(3), b(3), f(3), fc(3), rinv, rinv3
    real(real64) :: xx, yy, zz, xy, xz, yz, rt, rf, tf, tl, bf
    integer(int64) :: i, j, chunk_start, count, column, target, e, slot, lo, hi
    integer :: k, c, s
    logical :: direct

    if (m <= 0) return
    if (present(ssq_sum).and..not.(present(ssq_id).and.present(ssq_weights).and.present(ssq_linear))) &
      error stop 'quatapprox16: incomplete DLPn SSQ correction'
    if (m > int(huge(1_int32),int64)/12 .or. nbd > huge(1_int32)) error stop 'quatapprox16: BLAS dimensions'
    if (present(at).eqv.present(density)) error stop 'quatapprox16: expected one DLPn coefficient array'
    allocate(linear(3,0:3,m))
    chunk_size=merge(m,64_int64,present(density))
    if (present(density)) then
      allocate(field(nbd,12*m))
      call contract_harmonic_field(m,nbd,edge_basis,field=field,fields=3,tx=tx,density=density,order=1, &
           linear=linear,gas=g_asvestas)
    else
      do j=1,m
        do s=0,3
          linear(:,s,j)=0.0_real64
          g_asvestas(s,j)=0.0_real64
          do k=1,2
            q=conjg(at(:,k+1,s,j))
            linear(:,s,j)=linear(:,s,j)+edge_field(q,linear_basis(:,k))
            g_asvestas(s,j)=g_asvestas(s,j)+real(sum(q(2:4)*linear_basis(:,k)),real64)
          end do
        end do
      end do
    end if
    if (present(ssq_sum)) then
      do j=1,m
        ssq_sum(:,j)=matmul(linear(:,0,j),ssq_linear(:,:,j))
      end do
    end if
    if (nbd == 0) return
#ifdef QUATAPPROX16_APPLE_ARM64
    ! The four coefficient sets of each target through the DLP's reduced
    ! contraction on NEON and SME or dgemm; it declines extreme input ranges.
    if (present(at).and..not.present(ssq_sum)) then
      if (qa16_arm_edge_fields(m,tx,nbd,sxbd,dsxbd,edge_basis,at,linear,g1,g3,1_int64,g5=g5,f0=f0) == 0) return
    end if
#endif
    if (.not.present(density)) then
      direct=needs_direct_field(4*m,nbd,at,edge_basis)
      allocate(field(nbd,12*min(m,chunk_size)))
    end if
    do chunk_start=1,m,chunk_size
      count=min(chunk_size,m-chunk_start+1)
      ! Column 4*(j-1)+s+1 holds the field of at(:,:,s,j), one component per
      ! block of 4*count columns.
      if (.not.present(density)) then
        if (direct) then
          call contract_direct_field(4*count,nbd,edge_basis,at(:,:,:,chunk_start:chunk_start+count-1),field)
        else
          call contract_harmonic_field(4*count,nbd,edge_basis,at(:,:,:,chunk_start:chunk_start+count-1),field,3)
        end if
      end if
      ! Contract swapped edges before the three field derivatives are discarded.
      if (present(ssq_sum)) then
        do j=1,count
          target=chunk_start+j-1
          do e=1,3
            slot=ssq_id(e,target)
            if (slot==0) cycle
            lo=(e-1)*(nbd/3)+1
            hi=e*(nbd/3)
            do k=1,3
              column=4*((k-1)*count+j-1)+1
              do c=1,3
                ssq_sum(c,target)=ssq_sum(c,target)+dot_product(field(lo:hi,column),ssq_weights(:,k,c,slot)) &
                     +dot_product(field(lo:hi,column+c),ssq_weights(:,k,0,slot))
              end do
            end do
          end do
        end do
      end if
#ifdef QUATAPPROX16_LINUX_X86
      call qa16_x86_edge_fields(count,nbd,4_int64,tx(1,chunk_start),sxbd,dsxbd,field,linear(1,0,chunk_start), &
           g1(1,1,chunk_start),g3(1,1,chunk_start),g5=g5(1,1,chunk_start),f0=f0(1,1,chunk_start))
#else
      do j=1,count
        target=chunk_start+j-1
        do i=1,nbd
          r=sxbd(:,i)-tx(:,target)
          tangent=dsxbd(:,i)
          xx=r(1)*r(1)
          yy=r(2)*r(2)
          zz=r(3)*r(3)
          xy=r(1)*r(2)
          xz=r(1)*r(3)
          yz=r(2)*r(3)
          rinv=1.0_real64/sqrt(xx+yy+zz)
          rinv3=rinv*rinv*rinv
          b(1)=-(yy+zz)*tangent(1)+xy*tangent(2)+xz*tangent(3)
          b(2)=xy*tangent(1)-(xx+zz)*tangent(2)+yz*tangent(3)
          b(3)=xz*tangent(1)+yz*tangent(2)-(xx+yy)*tangent(3)
          column=4*(j-1)+1
          f=[field(i,column),field(i,4*count+column),field(i,8*count+column)]
          rt=dot_product(r,tangent)
          rf=dot_product(r,f)
          tf=dot_product(tangent,f)
          tl=dot_product(tangent,linear(:,0,target))
          bf=dot_product(b,f)
          f0(i,:,target)=f
          do c=1,3
            column=4*(j-1)+c+1
            fc=[field(i,column),field(i,4*count+column),field(i,8*count+column)]
            g1(i,c,target)=rinv*dot_product(tangent,linear(:,c,target))
            g3(i,c,target)=rinv3*(dot_product(b,fc)+r(c)*tl-f(c)*rt-tangent(c)*rf+2.0_real64*r(c)*tf)
            g5(i,c,target)=3.0_real64*r(c)*bf*rinv3*rinv*rinv
          end do
        end do
      end do
#endif
    end do
  end subroutine

  ! Degree zero and one are explicit. Higher degrees use the three field
  ! weights per edge node. A second set is needed only for a simultaneous SLP.
  subroutine scalar_edge_weights(m, tx, nbd, sxbd, dsxbd, w1, w3, omega, weights, moments, f0_weights, phi_weights)
    integer(int64), intent(in) :: m, nbd
    real(real64), intent(in) :: tx(3,m), sxbd(3,nbd), dsxbd(3,nbd), w1(nbd,m), w3(nbd,m), omega(m)
    real(real64), intent(out) :: weights(:,:,:)
    complex(real64), intent(out) :: moments(:,:,:)
    real(real64), intent(in), optional :: f0_weights(nbd,3,m)
    real(real64), intent(out), optional :: phi_weights(nbd,3,m)
    real(real64) :: r(3), tangent(3), b(3), a(3), rinv, rinv3, lambda(3), lambda_chi(3)
    real(real64) :: xx, yy, zz, xy, xz, yz
    complex(real64) :: f(3)
    integer(int64) :: i, j, sets
    integer :: k
    logical :: slp

    ! The fused SLP also has two sets per target, but reuses alpha for the
    ! value term instead of storing a separate array of negative weights.
    slp=size(weights,3,kind=int64)==2*m
    sets=merge(2,1,slp)
    do j=1,m
      lambda=0.0_real64
      lambda_chi=0.0_real64
      do i=1,nbd
        r=sxbd(:,i)-tx(:,j)
        tangent=dsxbd(:,i)
        xx=r(1)*r(1)
        yy=r(2)*r(2)
        zz=r(3)*r(3)
        xy=r(1)*r(2)
        xz=r(1)*r(3)
        yz=r(2)*r(3)
        rinv=1.0_real64/sqrt(xx+yy+zz)
        rinv3=rinv*rinv*rinv
        b(1)=-(yy+zz)*tangent(1)+xy*tangent(2)+xz*tangent(3)
        b(2)=xy*tangent(1)-(xx+zz)*tangent(2)+yz*tangent(3)
        b(3)=xz*tangent(1)+yz*tangent(2)-(xx+yy)*tangent(3)
        weights(i,:,sets*(j-1)+1)=w3(i,j)*rinv3*b
        if (present(f0_weights)) weights(i,:,sets*(j-1)+1)=weights(i,:,sets*(j-1)+1)+f0_weights(i,:,j)
        lambda=lambda+w1(i,j)*rinv*tangent
        if (slp) then
          a(1)=r(2)*tangent(3)-r(3)*tangent(2)
          a(2)=r(3)*tangent(1)-r(1)*tangent(3)
          a(3)=r(1)*tangent(2)-r(2)*tangent(1)
          weights(i,:,2*j)=w1(i,j)*rinv*a
          lambda_chi=lambda_chi+w1(i,j)*rinv*a
          ! Transpose grad(g) - value(d), including the K3 correction in the first set.
          if (present(phi_weights)) phi_weights(i,:,j)=-weights(i,:,2*j-1)
        end if
      end do
      ! The degree-one rows take the field q0*f+qv x f and, for the DLP,
      ! g_asvestas=qv.f of the linear basis f (edge_field), against lambda and
      ! omega: Re(conjg(at).h) with h=(lambda.f, omega*f+f x lambda).
      do k=1,2
        f=linear_basis(:,k)
        moments(1,k+1,sets*(j-1)+1)=sum(lambda*f)
        moments(2:4,k+1,sets*(j-1)+1)=omega(j)*f+[f(2)*lambda(3)-f(3)*lambda(2),f(3)*lambda(1)-f(1)*lambda(3), &
             f(1)*lambda(2)-f(2)*lambda(1)]
        if (slp) then
          moments(1,k+1,2*j)=sum(lambda_chi*f)
          moments(2:4,k+1,2*j)=[f(2)*lambda_chi(3)-f(3)*lambda_chi(2),f(3)*lambda_chi(1)-f(1)*lambda_chi(3), &
               f(1)*lambda_chi(2)-f(2)*lambda_chi(1)]
        end if
      end do
      ! The DLP has no degree-zero row; the SLP's takes the solid angle and,
      ! against -dy.Re(at_v(1))/R, the 1/R weights.
      moments(:,1,sets*(j-1)+1)=0.0_real64
      if (slp) moments(:,1,2*j)=[omega(j),-lambda]
    end do
  end subroutine

#if defined(QUATAPPROX16_APPLE_ARM64) || defined(QUATAPPROX16_LINUX_X86)
  ! H^T times the three field weights. Differentiating degrees 2:16 uses
  ! the 255 real harmonic modes of degrees 1:15.
  subroutine edge_harmonic_product(m, nbd, edge_basis, weights, product)
    integer(int64), intent(in) :: m, nbd
    real(real64), intent(in) :: edge_basis(nbd,edge_width), weights(nbd,3,m)
    real(real64), allocatable, intent(out) :: product(:,:,:)
    integer(int32), parameter :: width=nterms*nterms-1
    real(real64), allocatable :: harmonics(:,:)

    allocate(product(width,3,m))
    if (nbd == 0) then
      product=0
      return
    end if
    allocate(harmonics(nbd,width))
#ifdef QUATAPPROX16_APPLE_ARM64
    call qa16_arm_edge_harmonics(nbd,edge_basis,harmonics)
#else
    call qa16_x86_edge_harmonics(nbd,edge_basis,harmonics)
#endif
    call dgemm('T','N',width,int(3*m,int32),int(nbd,int32),1.0_real64,harmonics,int(nbd,int32), &
               weights,int(nbd,int32),0.0_real64,product,width)
  end subroutine

  ! Scalar DLP matrix rows before contraction with the fitted densities.
  ! NEON consumes the derivative stencil inside backward LocLoc for all degrees.
  subroutine qa16_lap3ddlp_edge_translate_r64(m, tx, nbd, sxbd, dsxbd, edge_basis, w1, w3, omega, rows, f0_weights, apply)
    use local_expansion_translation_mod, only: qa16_omegasdlp_r64
    integer(int64), intent(in) :: m, nbd
    real(real64), intent(in) :: tx(3,m), sxbd(3,nbd), dsxbd(3,nbd), edge_basis(nbd,edge_width)
    real(real64), intent(in) :: w1(nbd,m), w3(nbd,m), omega(m)
    real(real64), intent(out) :: rows(m,136,4)
    real(real64), intent(in), optional :: f0_weights(nbd,3,m)
    complex(real64), allocatable :: low(:,:,:)
    logical(c_bool), optional, intent(in) :: apply
    real(real64), allocatable :: weights(:,:,:), product(:,:,:)

    if (m <= 0) return
    if (m > int(huge(1_int32),int64)/3 .or. nbd > huge(1_int32)) error stop 'quatapprox16: BLAS dimensions'
#ifdef QUATAPPROX16_APPLE_ARM64
    if (qa16_arm_sme_available() /= 0 .and. nbd > 0) then
      ! Retain the existing SME products when enabled.
      block
        complex(real64), allocatable :: ialpha(:,:,:)
        allocate(ialpha(4,ncoeff,m))
        call build_tc_chialpha(m,tx,nbd,sxbd,dsxbd,edge_basis,w1,w3,omega,ialpha,f0_weights=f0_weights)
        call qa16_omegasdlp_r64(m,tx,ialpha,rows)
      end block
      return
    end if
#endif
    allocate(weights(nbd,3,m),low(4,3,m))
    call scalar_edge_weights(m,tx,nbd,sxbd,dsxbd,w1,w3,omega,weights,low,f0_weights)
    call edge_harmonic_product(m,nbd,edge_basis,weights,product)
#ifdef QUATAPPROX16_APPLE_ARM64
    call qa16_arm_dlp_edge_translate(m,tx,product,low,rows)
#else
    call qa16_x86_dlp_edge_translate(m,tx,product,low,rows,apply)
#endif
  end subroutine

  ! DLPn has four moment sets per target. Keep the NEON scratch local to
  ! one batch. The three gradient blocks and optional scalar block can
  ! occupy disjoint rows of the same (4*m,136,4) contraction buffer.
  subroutine qa16_lap3ddlpn_edge_translate_r64(m, tx, nbd, sxbd, dsxbd, edge_basis, w1, w3, w5, &
                                              omega, gradomega, moments, f0_weights, ssq_id, ssq_weights, &
                                              ssq_linear, scalar_moments, apply)
#ifdef QUATAPPROX16_APPLE_ARM64
    use qa16_arm_mod, only: qa16_arm_dlpn_backward
#endif
    use local_expansion_translation_mod, only: qa16_omegasdlp_r64
    integer(int64), intent(in) :: m, nbd
    real(real64), intent(in) :: tx(3,m), sxbd(3,nbd), dsxbd(3,nbd), edge_basis(nbd,edge_width)
    real(real64), intent(in) :: w1(nbd,m), w3(nbd,m), w5(nbd,m), omega(m), gradomega(3,m)
    real(real64), intent(out) :: moments(:,:,:)                 ! (3*m,136,4)
    real(real64), intent(out), optional :: scalar_moments(:,:,:) ! (m,136,4)
    real(real64), intent(in), optional :: f0_weights(nbd,3,3,m)
    integer(int64), intent(in), optional :: ssq_id(3,m)
    real(real64), intent(in), optional :: ssq_weights(nbd/3,3,0:3,*), ssq_linear(3,3,m)
    logical(c_bool), optional, intent(in) :: apply
#ifdef QUATAPPROX16_LINUX_X86
    integer(int64), parameter :: dlpn_edge_batch=24
#else
    integer(int64), parameter :: dlpn_edge_batch=32
#endif
    integer(int64) :: first, last, nt, batch
    integer :: c
#ifdef QUATAPPROX16_APPLE_ARM64
    logical :: use_sme
#endif

    if (m <= 0) return
    if ((present(ssq_id).neqv.present(ssq_weights)).or.(present(ssq_id).neqv.present(ssq_linear))) &
      error stop 'quatapprox16: incomplete DLPn SSQ correction'
    if (present(ssq_id).and.present(f0_weights)) error stop 'quatapprox16: conflicting DLPn corrections'
#ifdef QUATAPPROX16_APPLE_ARM64
    use_sme=qa16_arm_sme_available()/=0
    batch=merge(m,dlpn_edge_batch,use_sme)
#else
    batch=dlpn_edge_batch
#endif
    do first=1,m,batch
      last=min(first+batch-1,m)
      nt=last-first+1
      block
        complex(real64), allocatable :: ialpha(:,:,:,:)
        real(real64), allocatable :: local_moments(:,:,:,:)

        allocate(ialpha(4,ncoeff,0:3,nt),local_moments(nt,136,4,3))
        if (present(ssq_id)) then
          call qa16_build_tc_chialpha_r64(nt,tx(:,first:last),nbd,sxbd,dsxbd,edge_basis, &
               w1(:,first:last),w3(:,first:last),w5(:,first:last),omega(first:last),gradomega(:,first:last),ialpha, &
               ssq_id=ssq_id(:,first:last),ssq_weights=ssq_weights,ssq_linear=ssq_linear(:,:,first:last))
        else if (present(f0_weights)) then
          call qa16_build_tc_chialpha_r64(nt,tx(:,first:last),nbd,sxbd,dsxbd,edge_basis, &
               w1(:,first:last),w3(:,first:last),w5(:,first:last),omega(first:last), &
               gradomega(:,first:last),ialpha,f0_weights(:,:,:,first:last))
        else
          call qa16_build_tc_chialpha_r64(nt,tx(:,first:last),nbd,sxbd,dsxbd,edge_basis, &
               w1(:,first:last),w3(:,first:last),w5(:,first:last),omega(first:last), &
               gradomega(:,first:last),ialpha)
        end if

#ifdef QUATAPPROX16_APPLE_ARM64
        if (use_sme) then
          call qa16_omegasdlp_r64(nt,tx(:,first:last),ialpha,local_moments,gradient=.true.)
        else
          call qa16_arm_dlpn_backward(nt,tx(:,first:last),ialpha,local_moments)
        end if
#elif defined(QUATAPPROX16_LINUX_X86)
        call qa16_x86_dlpn_backward(nt,tx(:,first:last),ialpha,local_moments,apply)
#else
        call qa16_omegasdlp_r64(nt,tx(:,first:last),ialpha,local_moments,gradient=.true.)
#endif
        do c=1,3
          moments((c-1)*m+first:(c-1)*m+last,:,:)=local_moments(:,:,:,c)
        end do
        if (present(scalar_moments)) then
          ! T^T I_0 uses the same SSQ-corrected moments as the derivative terms.
          call qa16_omegasdlp_r64(nt,tx(:,first:last),ialpha(:,:,0,:),local_moments)
          scalar_moments(first:last,:,:)=local_moments(:,:,:,1)
        end if
      end block
    end do
  end subroutine

#ifdef QUATAPPROX16_APPLE_ARM64
  ! Return H_line a and (J+J^T)a for local normal a. Keep the angular Hessian separate.
  subroutine qa16_sto3ddlpn_translate_edge_integrand_r64(m,tx,normal,nbd,edge_basis,fit,la,mu,omega,gradomega, &
                                                        line,gas,trace,sym_jac_a,info)
    use qa16_arm_mod, only: qa16_arm_sto_dlpn_translate_edge
    integer(int64), intent(in) :: m,nbd
    real(real64), intent(in) :: tx(3,m),normal(3,m),edge_basis(nbd,edge_width),fit(5,136,4)
    real(real64), intent(in) :: la(3,0:9,m),mu(3,0:9,nbd,m),omega(m),gradomega(3,m)
    real(real64), intent(out) :: line(3,m),gas(0:9,m),trace(m),sym_jac_a(3,m)
    integer, intent(out) :: info

    info=qa16_arm_sto_dlpn_translate_edge(m,tx,normal,nbd,edge_basis,fit,la,mu,omega,gradomega,line,gas,trace,sym_jac_a)
  end subroutine qa16_sto3ddlpn_translate_edge_integrand_r64

  ! Project the six corrected second derivatives onto the local target normal
  ! before the harmonic product. Keep the value and all three first derivatives.
  subroutine qa16_sto3ddlpn_edge_translate_r64(m,tx,normal,nbd,edge_basis,la,mu,omega,gradomega,hessomega, &
                                              moments,gradient_moments,info)
    use qa16_arm_mod, only: qa16_arm_sto_dlpn_backward
    integer(int64), intent(in) :: m,nbd
    real(real64), intent(in) :: tx(3,m),normal(3,m),edge_basis(nbd,edge_width),la(3,0:9,m),mu(3,0:9,nbd,m)
    real(real64), intent(in) :: omega(m),gradomega(3,m),hessomega(3,3,m)
    real(real64), intent(out) :: moments(3*m,136,4),gradient_moments(3*m,136,4)
    integer, intent(out) :: info
    integer(int64), parameter :: edge_batch=16
    integer, parameter :: slot(3,3)=reshape([4,5,6,5,7,8,6,8,9],[3,3])
    integer(int64) :: first,last,nt,j,t
    integer :: l,s,k,c,u,v,r
    real(real64) :: angle(0:6),w(3),a(3)
    complex(real64) :: f(3)
    complex(real64), allocatable :: ialpha(:,:,:,:)
    real(real64), allocatable :: weights(:,:,:,:),local_moments(:,:,:,:)

    info=0
    do first=1,m,edge_batch
      last=min(first+edge_batch-1,m)
      nt=last-first+1
      allocate(ialpha(4,ncoeff,0:6,nt),weights(nbd,3,0:6,nt),local_moments(nt,136,4,6),stat=info)
      if (info/=0) return
      do j=1,nt
        t=first+j-1
        a=normal(:,t)
        angle(0)=omega(t)
        angle(1:3)=gradomega(:,t)
        angle(4:6)=matmul((hessomega(:,:,t)+transpose(hessomega(:,:,t)))/2,a)
        do s=0,6
          if (s<=3) then
            w=la(:,s,t)
            do c=1,3
              weights(:,c,s,j)=mu(c,s,:,t)
            end do
          else
            u=slot(1,s-3)
            v=slot(2,s-3)
            r=slot(3,s-3)
            w=a(1)*la(:,u,t)+a(2)*la(:,v,t)+a(3)*la(:,r,t)
            do c=1,3
              weights(:,c,s,j)=a(1)*mu(c,u,:,t)+a(2)*mu(c,v,:,t)+a(3)*mu(c,r,:,t)
            end do
          end if
          ialpha(:,1,s,j)=0
          do k=1,2
            f=linear_basis(:,k)
            ialpha(1,k+1,s,j)=sum(w*f)
            ialpha(2:4,k+1,s,j)=angle(s)*f+[f(2)*w(3)-f(3)*w(2), &
                 f(3)*w(1)-f(1)*w(3),f(1)*w(2)-f(2)*w(1)]
          end do
        end do
      end do
      call contract_direct_field_transposed(7*nt,nbd,edge_basis,weights,ialpha,.true.)
      call qa16_arm_sto_dlpn_backward(nt,tx(:,first:last),normal(:,first:last),ialpha, &
                                     local_moments(:,:,:,1:3),local_moments(:,:,:,4:6))
      do l=1,3
        moments((l-1)*m+first:(l-1)*m+last,:,:)=local_moments(:,:,:,l)
        gradient_moments((l-1)*m+first:(l-1)*m+last,:,:)=local_moments(:,:,:,3+l)
      end do
      deallocate(ialpha,weights,local_moments)
    end do
  end subroutine qa16_sto3ddlpn_edge_translate_r64
#endif

  ! Both sets use degrees 1:15 for the gradient stencil. The chi value
  ! contribution uses the negative of the K3-corrected alpha product through
  ! degree 16, so one product supplies all three contributions.
  subroutine qa16_lap3dslp_edge_translate_r64(m, tx, nbd, sxbd, dsxbd, edge_basis, edge_values, &
                                             w1, w3, omega, alpha, chi, f0_weights, apply)
    use local_expansion_translation_mod, only: qa16_omegasdlp_r64
    integer(int64), intent(in) :: m, nbd
    real(real64), intent(in) :: tx(3,m), sxbd(3,nbd), dsxbd(3,nbd), edge_basis(nbd,edge_width)
    real(real64), intent(in) :: edge_values(nbd,value_width), w1(nbd,m), w3(nbd,m), omega(m)
    real(real64), intent(out) :: alpha(m,136,4), chi(m,136,4)
    real(real64), intent(in), optional :: f0_weights(nbd,3,m)
    integer(int32), parameter :: width=nmodes-1
    logical(c_bool), optional, intent(in) :: apply
    complex(real64), allocatable :: low(:,:,:)
    real(real64), allocatable :: weights(:,:,:), harmonics(:,:), product(:,:,:)
    integer :: l, p, row, col

    if (m <= 0) return
    if (m > int(huge(1_int32),int64)/6 .or. nbd > huge(1_int32)) error stop 'quatapprox16: BLAS dimensions'
#ifdef QUATAPPROX16_APPLE_ARM64
    if (qa16_arm_sme_available() /= 0 .and. nbd > 0) then
      ! Keep the existing separate moment construction and translations on SME.
      block
        complex(real64), allocatable :: ialpha(:,:,:), ichi(:,:,:)
        allocate(ialpha(4,ncoeff,m),ichi(4,ncoeff,m))
        call build_tc_chialpha(m,tx,nbd,sxbd,dsxbd,edge_basis,w1,w3,omega,ialpha,edge_values,ichi,f0_weights)
        call qa16_omegasdlp_r64(m,tx,ichi,chi,slp=.true.)
        call qa16_omegasdlp_r64(m,tx,ialpha,alpha)
      end block
      return
    end if
#endif

    allocate(weights(nbd,3,2*m),low(4,3,2*m),product(width,3,2*m))
    call scalar_edge_weights(m,tx,nbd,sxbd,dsxbd,w1,w3,omega,weights,low,f0_weights)
    if (nbd == 0) then
      product=0
    else
      ! Pack order zero once, followed by real/imaginary pairs for -1 through -l.
      allocate(harmonics(nbd,width))
      do l=1,nterms
        row=l*(l+1)/2+l
        col=l*l
        harmonics(:,col)=edge_values(:,row)
        do p=1,l
          harmonics(:,col+2*p-1)=edge_values(:,row-p)
          harmonics(:,col+2*p)=edge_values(:,ncoeff-1+row-p)
        end do
      end do
      call dgemm('T','N',width,int(6*m,int32),int(nbd,int32),1.0_real64,harmonics,int(nbd,int32), &
                 weights,int(nbd,int32),0.0_real64,product,width)
    end if
#ifdef QUATAPPROX16_APPLE_ARM64
    call qa16_arm_slp_edge_translate(m,tx,product,low,alpha,chi)
#else
    call qa16_x86_slp_edge_translate(m,tx,product,low,alpha,chi,apply)
#endif
  end subroutine
#endif

#if defined(QUATAPPROX16_APPLE_ARM64) || defined(QUATAPPROX16_LINUX_X86)
  ! The real harmonics of degrees 1:16 at the edge nodes in basis(:,:,2) and
  ! their derivatives along the edge in basis(:,:,1), once per panel. Columns
  ! follow edge_harmonic_product: order zero, then real/imaginary pairs.
  subroutine qa16_lap3d_line_basis_r64(nbd, dsxbd, edge_basis, edge_values, basis)
    integer(int64), intent(in) :: nbd
    real(real64), intent(in) :: dsxbd(3,nbd), edge_basis(nbd,edge_width), edge_values(nbd,value_width)
    real(real64), intent(out) :: basis(nbd,nmodes-1,2)
    real(real64) :: slope(nbd,2)
    integer :: l, p, row, col, part, c, start

    do l=1,nterms
      row=l*(l+1)/2+l
      col=l*l
      do p=0,l
        if (l == 1) then
          slope(:,1)=matmul(real(linear_basis(:,2-p),real64),dsxbd)
          slope(:,2)=matmul(aimag(linear_basis(:,2-p)),dsxbd)
        else
          slope=0.0_real64
          do part=1,2
            do c=1,3
              start=(c-1)*gradient_width+(part-1)*nhigher+row-p-2
              slope(:,part)=slope(:,part)+dsxbd(c,:)*edge_basis(:,start)
            end do
          end do
        end if
        if (p == 0) then
          basis(:,col,1)=slope(:,1)
          basis(:,col,2)=edge_values(:,row)
        else
          basis(:,col+2*p-1:col+2*p,1)=slope
          basis(:,col+2*p-1,2)=edge_values(:,row-p)
          basis(:,col+2*p,2)=edge_values(:,ncoeff-1+row-p)
        end if
      end do
    end do
  end subroutine

  ! Moments of a line weight vector w and a solid angle for the degree-one
  ! rows of the coefficients, as in scalar_edge_weights.
  pure function linear_moments(w, angle) result(low)
    real(real64), intent(in) :: w(3), angle
    complex(real64) :: low(4,3), f(3)
    integer :: k

    low(:,1)=0.0_real64
    do k=1,2
      f=linear_basis(:,k)
      low(1,k+1)=sum(w*f)
      low(2:4,k+1)=angle*f+[f(2)*w(3)-f(3)*w(2),f(3)*w(1)-f(1)*w(3),f(1)*w(2)-f(2)*w(1)]
    end do
  end function

  ! qa16_lap3ddlp_edge_translate_r64, or with chi qa16_lap3dslp_edge_translate_r64,
  ! with the 1/R^3 term integrated by parts: b.phi/R^3 becomes r.dphi/ds/R on a
  ! closed curve. Only the 1/R weights w1 enter. basis is from
  ! qa16_lap3d_line_basis_r64.
  subroutine qa16_lap3dsdlp_line_moments_r64(m, tx, nbd, sxbd, dsxbd, basis, w1, omega, alpha, chi, apply)
    integer(int64), intent(in) :: m, nbd
    real(real64), intent(in) :: tx(3,m), sxbd(3,nbd), dsxbd(3,nbd), basis(nbd,nmodes-1,2), w1(nbd,m), omega(m)
    real(real64), intent(out) :: alpha(m,136,4)
    real(real64), intent(out), optional :: chi(m,136,4)
    logical(c_bool), intent(in), optional :: apply
    real(real64), allocatable :: weights(:,:,:,:), product(:,:,:), pair(:,:,:,:)
    complex(real64), allocatable :: low(:,:,:)
    real(real64) :: r(nbd,3), t(nbd,3), q(nbd), lambda(3), lambda_chi(3)
    integer(int64) :: j
    integer(int32), parameter :: gradient=nterms*nterms-1
    integer(int32) :: width
    integer :: c, sets

    if (m <= 0) return
    if (m > int(huge(1_int32),int64)/6 .or. nbd > huge(1_int32)) error stop 'quatapprox16: BLAS dimensions'
    ! The SLP value field needs degree 16 of the first set as well.
    sets=merge(2,1,present(chi))
    width=merge(nmodes-1,gradient,present(chi))
    allocate(weights(nbd,3,m,sets),low(4,3,sets*m),product(width,3,m))
    t=transpose(dsxbd)
    do j=1,m
      do c=1,3
        r(:,c)=sxbd(c,:)-tx(c,j)
      end do
      q=w1(:,j)/sqrt(r(:,1)**2+r(:,2)**2+r(:,3)**2)
      lambda=matmul(dsxbd,q)
      do c=1,3
        weights(:,c,j,1)=q*r(:,c)
      end do
      if (sets == 2) then
        weights(:,1,j,2)=q*(r(:,2)*t(:,3)-r(:,3)*t(:,2))
        weights(:,2,j,2)=q*(r(:,3)*t(:,1)-r(:,1)*t(:,3))
        weights(:,3,j,2)=q*(r(:,1)*t(:,2)-r(:,2)*t(:,1))
        lambda_chi=sum(weights(:,:,j,2),dim=1)
      end if
      low(:,:,sets*(j-1)+1)=linear_moments(lambda,omega(j))
      if (sets == 2) then
        low(:,:,2*j)=linear_moments(lambda_chi,0.0_real64)
        low(:,1,2*j)=[omega(j),-lambda]
      end if
    end do
    call dgemm('T','N',width,int(3*m,int32),int(nbd,int32),1.0_real64,basis,int(nbd,int32), &
               weights,int(nbd,int32),0.0_real64,product,width)
    if (sets == 1) then
#ifdef QUATAPPROX16_APPLE_ARM64
      call qa16_arm_dlp_edge_translate(m,tx,product,low,alpha)
#else
      call qa16_x86_dlp_edge_translate(m,tx,product,low,alpha,apply)
#endif
    else
      allocate(pair(width,3,2,m))
      pair(:,:,1,:)=product
      call dgemm('T','N',gradient,int(3*m,int32),int(nbd,int32),1.0_real64,basis(1,1,2),int(nbd,int32), &
                 weights(1,1,1,2),int(nbd,int32),0.0_real64,product,width)
      pair(:gradient,:,2,:)=product(:gradient,:,:)
#ifdef QUATAPPROX16_APPLE_ARM64
      call qa16_arm_slp_edge_translate(m,tx,pair,low,alpha,chi)
#else
      call qa16_x86_slp_edge_translate(m,tx,pair,low,alpha,chi,apply)
#endif
    end if
  end subroutine

  ! The same moments for the gradient (order=1) or Hessian (order=2, xx xy xz
  ! yy yz zz) of the DLP at the targets, in blocks of m rows per component. w
  ! holds 1/R and its target derivatives times the line weights
  ! (linepot16_lap3ddlp_line_weights_r64), so set s weighs D_s(r/R). For
  ! order=1, scalar_moments are the moments of the DLP itself.
  subroutine qa16_lap3ddlp_line_derivative_moments_r64(m, order, tx, nbd, sxbd, dsxbd, basis, w, omega, gradomega, &
                                                       hessomega, moments, scalar_moments, apply)
#ifdef QUATAPPROX16_APPLE_ARM64
    use qa16_arm_mod, only: qa16_arm_dlpn_backward, qa16_arm_dlpnn_backward
#else
    use qa16_x86_mod, only: qa16_x86_dlpnn_backward
#endif
    integer(int64), intent(in) :: m, nbd
    integer, intent(in) :: order
    real(real64), intent(in) :: tx(3,m), sxbd(3,nbd), dsxbd(3,nbd), basis(nbd,nmodes-1,2)
    real(real64), intent(in) :: w(nbd,6*order-2,m), omega(m), gradomega(3,m), hessomega(6,m)
    real(real64), intent(out) :: moments(:,:,:)                  ! (3*order*m,136,4)
    real(real64), intent(out), optional :: scalar_moments(:,:,:) ! (m,136,4)
    logical(c_bool), intent(in), optional :: apply
    integer(int32), parameter :: width=nterms*nterms-1
    integer, parameter :: ix(6)=[1,1,1,2,2,3],iy(6)=[1,2,3,2,3,3]
    real(real64), allocatable :: weights(:,:,:,:), product(:,:,:,:), rows(:,:,:,:)
    complex(real64), allocatable :: low(:,:,:,:)
    real(real64) :: r(nbd,3), angle(0:9)
    integer(int64) :: first, last, nt, batch, j, t
    integer :: c, l, s, sets

    if (nbd > huge(1_int32)) error stop 'quatapprox16: BLAS dimensions'
    sets=6*order-2
    batch=merge(24_int64,16_int64,order == 1)
    angle=0.0_real64
    do first=1,m,batch
      last=min(first+batch-1,m)
      nt=last-first+1
      allocate(weights(nbd,3,0:sets-1,nt),product(width,3,0:sets-1,nt),rows(nt,136,4,3*order), &
               low(4,ncoeff,0:sets-1,nt))
      do j=1,nt
        t=first+j-1
        angle(0)=omega(t)
        angle(1:3)=gradomega(:,t)
        if (order == 2) angle(4:9)=hessomega(:,t)
        do c=1,3
          r(:,c)=sxbd(c,:)-tx(c,t)
        end do
        do s=0,sets-1
          low(:,:3,s,j)=linear_moments(matmul(dsxbd,w(:,s+1,t)),angle(s))
          do c=1,3
            weights(:,c,s,j)=w(:,s+1,t)*r(:,c)
          end do
        end do
        do c=1,3
          weights(:,c,c,j)=weights(:,c,c,j)-w(:,1,t)
        end do
        if (order == 2) then
          do l=1,6
            weights(:,ix(l),3+l,j)=weights(:,ix(l),3+l,j)-w(:,1+iy(l),t)
            weights(:,iy(l),3+l,j)=weights(:,iy(l),3+l,j)-w(:,1+ix(l),t)
          end do
        end if
      end do
      call dgemm('T','N',width,int(3*sets*nt,int32),int(nbd,int32),1.0_real64,basis,int(nbd,int32), &
                 weights,int(nbd,int32),0.0_real64,product,width)
      if (order == 1) then
        if (present(scalar_moments)) then
#ifdef QUATAPPROX16_APPLE_ARM64
          call qa16_arm_dlp_edge_translate(nt,tx(:,first:last),product(:,:,0,:),low(:,:3,0,:),rows)
#else
          call qa16_x86_dlp_edge_translate(nt,tx(:,first:last),product(:,:,0,:),low(:,:3,0,:),rows,apply)
#endif
          scalar_moments(first:last,:,:)=rows(:,:,:,1)
        end if
      end if
#ifdef QUATAPPROX16_APPLE_ARM64
      call qa16_arm_dlp_edge_moments(sets*nt,product,low)
      if (order == 1) call qa16_arm_dlpn_backward(nt,tx(:,first:last),low,rows)
      if (order == 2) call qa16_arm_dlpnn_backward(nt,tx(:,first:last),low,rows)
#else
      if (order == 1) then
        call qa16_x86_dlp_edge_moments(sets*nt,product,low)
        call qa16_x86_dlpn_backward(nt,tx(:,first:last),low,rows,apply)
      else
        call qa16_x86_dlpnn_backward(nt,tx(:,first:last),product,low(:,:3,:,:),rows)
      end if
#endif
      do c=1,3*order
        moments((c-1)*m+first:(c-1)*m+last,:,:)=rows(:,:,:,c)
      end do
      deallocate(weights,product,rows,low)
    end do
  end subroutine
#endif

  ! For targets tx with the 1/R and 1/R^3 line weights w1 and w3 at the edge
  ! nodes and the solid angle omega, ialpha(:,:,j) are the moments of
  ! edge_integrand_packed's integrands of target j's translated coefficients,
  !   sum g1*w1 + sum g3*w3 + g_asvestas*omega
  !     = sum over c and rows of Re(at(c,row,j))*Re(ialpha(c,row,j))+Im(at)*Im(ialpha),
  ! RRQ's Ialpha. Component p of edge_integrand_packed0123 is the integrand of
  ! e_p*at, whose moments through qa16_omegasdlp_r64 are those of ialpha times
  ! e_p on the right. With edge_values, ichi are the moments of
  ! qa16_lap3dslp_edge_integrand_r64's integrands, RRQ's Ichi.
  ! f0_weights adds the K3 remainder to the higher-degree gradient field.
  ! For SLP the same weights enter the value field with the opposite sign.
  subroutine build_tc_chialpha(m, tx, nbd, sxbd, dsxbd, edge_basis, w1, w3, omega, ialpha, edge_values, ichi, f0_weights)
    integer(int64), intent(in) :: m, nbd
    real(real64), intent(in) :: tx(3,m), sxbd(3,nbd), dsxbd(3,nbd), edge_basis(nbd,edge_width)
    real(real64), intent(in) :: w1(nbd,m), w3(nbd,m), omega(m)
    complex(real64), intent(out) :: ialpha(4,ncoeff,m)
    real(real64), intent(in), optional :: edge_values(nbd,value_width)
    complex(real64), intent(out), optional :: ichi(4,ncoeff,m)
    real(real64), intent(in), optional :: f0_weights(nbd,3,m)
    complex(real64), allocatable :: moments(:,:,:)
    real(real64), allocatable :: weights(:,:,:), phi_weights(:,:,:), phi(:,:,:)
    integer(int64) :: j, sets
    integer :: c
    logical :: slp

    if (m <= 0) return
    slp=present(edge_values) .and. present(ichi)
    if (m > int(huge(1_int32),int64)/6 .or. nbd > huge(1_int32)) error stop 'quatapprox16: BLAS dimensions'
    sets=merge(2,1,slp)
    ! Weights on the field of the higher rows (contract_direct_field), per
    ! target: set 1 is the DLP's b/R^3*w3, set 2 the SLP's a/R*w1.
    allocate(weights(nbd,3,sets*m),moments(4,ncoeff,sets*m))
    if (slp) allocate(phi_weights(nbd,3,m),phi(value_width,3,m))
    call scalar_edge_weights(m,tx,nbd,sxbd,dsxbd,w1,w3,omega,weights,moments,f0_weights,phi_weights)
    call contract_direct_field_transposed(sets*m,nbd,edge_basis,weights,moments,.false.)
    if (slp) then
      ! The SLP's -b.Re(qv F)/R^3 on the edge values of rows 2:ncoeff.
#ifdef QUATAPPROX16_APPLE_ARM64
      if (qa16_arm_sme_available() /= 0) then
        ! Added on SME into rows 2:ncoeff of the SLP's moments, the edge values
        ! of each part placed at component 1+c against field c.
        block
          real(real64), allocatable :: values(:,:,:,:,:), weights_t(:,:)
          integer :: part
          allocate(values(2,4,ncoeff-1,nbd,3),weights_t(m,3*nbd))
          values=0.0_real64
          do part=1,2
            do c=1,3
              values(part,1+c,:,:,c)=transpose(edge_values(:,(part-1)*(ncoeff-1)+1:part*(ncoeff-1)))
            end do
          end do
          weights_t=transpose(reshape(phi_weights,[3*nbd,m]))
          call qa16_arm_gemm(int(8*(ncoeff-1),int64),m,3*nbd,values,int(8*(ncoeff-1),int64),weights_t,m, &
                             moments(1,2,2),int(2*8*ncoeff,int64),1)
        end block
        do j=1,m
          ichi(:,:,j)=moments(:,:,2*j)
        end do
      else
#endif
      call dgemm('T','N',value_width,int(3*m,int32),int(nbd,int32),1.0_real64,edge_values,int(nbd,int32), &
                 phi_weights,int(nbd,int32),0.0_real64,phi,value_width)
      do j=1,m
        do c=1,3
          moments(c+1,2:,2*j)=moments(c+1,2:,2*j)+cmplx(phi(:ncoeff-1,c,j),phi(ncoeff:,c,j),real64)
        end do
        ichi(:,:,j)=moments(:,:,2*j)
      end do
#ifdef QUATAPPROX16_APPLE_ARM64
      end if
#endif
    end if
    do j=1,m
      ialpha(:,:,j)=moments(:,:,sets*(j-1)+1)
    end do
  end subroutine

  ! The same for qa16_lap3ddlpn_edge_integrand_r64's integrands of the
  ! translation and its target gradient (qa16_lap3ddlpn_translate_r64): with
  ! the 1/R^5 weights w5 as well, the solid angle omega and its gradient
  ! gradomega in the frame's coordinates, component c of
  !   sum g1(:,c)*w1 + sum g3(:,c)*w3 + sum g5(:,c)*w5 + g_asvestas(c)*omega
  !     + g_asvestas(0)*gradomega(c) + sum f0(:,:,j)*f0_weights(:,:,c,j)
  ! is the sum over the coefficient sets s of the moments of at(:,:,s,j):
  ! ialpha(:,:,0,j) for s=c, which are the DLP's (build_tc_chialpha), and
  ! ialpha(:,:,c,j) for s=0. f0_weights carries the caller's terms in f0.
  subroutine build_tc_chialpha_grad(m, tx, nbd, sxbd, dsxbd, edge_basis, w1, w3, w5, omega, gradomega, ialpha, &
       f0_weights, ssq_id, ssq_weights, ssq_linear)
    integer(int64), intent(in) :: m, nbd
    real(real64), intent(in) :: tx(3,m), sxbd(3,nbd), dsxbd(3,nbd), edge_basis(nbd,edge_width)
    real(real64), intent(in) :: w1(nbd,m), w3(nbd,m), w5(nbd,m), omega(m), gradomega(3,m)
    complex(real64), intent(out) :: ialpha(4,ncoeff,0:3,m)
    real(real64), intent(in), optional :: f0_weights(nbd,3,3,m)
    integer(int64), intent(in), optional :: ssq_id(3,m)
    real(real64), intent(in), optional :: ssq_weights(nbd/3,3,0:3,*), ssq_linear(3,3,m)
    real(real64), allocatable :: weights(:,:,:,:)
    real(real64) :: r(3), tangent(3), b(3), rinv, rinv3, rinv5, rt, lambda(3,0:3), scale_omega(0:3)
    real(real64) :: xx, yy, zz, xy, xz, yz
    complex(real64) :: f(3)
    integer(int64) :: i, j, slot, first, last
    integer :: k, c, e

    if (m <= 0) return
    if ((present(ssq_id).neqv.present(ssq_weights)).or.(present(ssq_id).neqv.present(ssq_linear))) &
      error stop 'quatapprox16: incomplete DLPn SSQ correction'
    if (m > int(huge(1_int32),int64)/12 .or. nbd > huge(1_int32)) error stop 'quatapprox16: BLAS dimensions'
    ! Set 0 weighs the field of at(:,:,c,j) for component c (the DLP's b/R^3*w3),
    ! set c that of at(:,:,0,j).
    allocate(weights(nbd,3,0:3,m))
    do j=1,m
      lambda=0.0_real64
      do i=1,nbd
        r=sxbd(:,i)-tx(:,j)
        tangent=dsxbd(:,i)
        xx=r(1)*r(1)
        yy=r(2)*r(2)
        zz=r(3)*r(3)
        xy=r(1)*r(2)
        xz=r(1)*r(3)
        yz=r(2)*r(3)
        rinv=1.0_real64/sqrt(xx+yy+zz)
        rinv3=rinv*rinv*rinv
        rinv5=rinv3*rinv*rinv
        b(1)=-(yy+zz)*tangent(1)+xy*tangent(2)+xz*tangent(3)
        b(2)=xy*tangent(1)-(xx+zz)*tangent(2)+yz*tangent(3)
        b(3)=xz*tangent(1)+yz*tangent(2)-(xx+yy)*tangent(3)
        rt=dot_product(r,tangent)
        weights(i,:,0,j)=w3(i,j)*rinv3*b
        lambda(:,0)=lambda(:,0)+w1(i,j)*rinv*tangent
        do c=1,3
          ! g3: -F(c) r.t - t(c) r.F + 2 r_c t.F, and r_c t.L; g5: 3 r_c b.F.
          weights(i,:,c,j)=w3(i,j)*rinv3*(2.0_real64*r(c)*tangent-tangent(c)*r)+3.0_real64*w5(i,j)*r(c)*rinv5*b
          weights(i,c,c,j)=weights(i,c,c,j)-w3(i,j)*rinv3*rt
          if (present(f0_weights)) weights(i,:,c,j)=weights(i,:,c,j)+f0_weights(i,:,c,j)
          lambda(:,c)=lambda(:,c)+w3(i,j)*rinv3*r(c)*tangent
        end do
      end do
      ! On SSQ edges w3 and w5 contain the weak weights. Transpose the two
      ! affine corrections onto the same four sets before the harmonic product.
      if (present(ssq_id)) then
        lambda(:,1:3)=lambda(:,1:3)+ssq_linear(:,:,j)
        do e=1,3
          slot=ssq_id(e,j)
          if (slot==0) cycle
          first=(e-1)*(nbd/3)+1
          last=e*(nbd/3)
          weights(first:last,:,:,j)=weights(first:last,:,:,j)+ssq_weights(:,:,:,slot)
        end do
      end if
      scale_omega(0)=omega(j)
      scale_omega(1:3)=gradomega(:,j)
      do c=0,3
        do k=1,2
          f=linear_basis(:,k)
          ialpha(1,k+1,c,j)=sum(lambda(:,c)*f)
          ialpha(2:4,k+1,c,j)=scale_omega(c)*f+[f(2)*lambda(3,c)-f(3)*lambda(2,c), &
               f(3)*lambda(1,c)-f(1)*lambda(3,c),f(1)*lambda(2,c)-f(2)*lambda(1,c)]
        end do
        ialpha(:,1,c,j)=0.0_real64
      end do
    end do
    call contract_direct_field_transposed(4*m,nbd,edge_basis,weights,ialpha,.true.)
  end subroutine

  ! The transpose of contract_direct_field with its edge basis: for the weights
  ! of each column on the three field components at the edge nodes, the
  ! moments of rows 4:ncoeff of the coefficients.
  subroutine contract_direct_field_transposed(ncol, nbd, edge_basis, weights, moments, use_harmonics)
    integer(int64), intent(in) :: ncol, nbd
    real(real64), intent(in) :: edge_basis(nbd,edge_width), weights(nbd,3,ncol)
    complex(real64), intent(inout) :: moments(4,ncoeff,ncol)
    logical, intent(in) :: use_harmonics
    real(real64), allocatable :: p(:,:,:)
    real(real64) :: split(gradient_width,4)
    integer(int64) :: j

#ifdef QUATAPPROX16_APPLE_ARM64
    if (qa16_arm_sme_available() /= 0) then
      ! One SME product writes rows 4:ncoeff of the moments: the column blocks
      ! below folded into the edge basis, basis(part,c,mode,i,f) for the real
      ! and imaginary parts of component c against field f at node i, with the
      ! edge nodes and fields in both factors' outer index.
      block
        real(real64), allocatable :: basis(:,:,:,:,:), weights_t(:,:)
        integer :: f, part, b, start
        allocate(basis(2,4,nhigher,nbd,3),weights_t(ncol,3*nbd))
        basis=0.0_real64
        do part=1,2
          do f=1,3
            ! Component 1 takes block f of field f; component 1+f the cross
            ! product's block f+1 of field f+2 less block f+2 of field f+1.
            do b=1,3
              start=(b-1)*gradient_width+(part-1)*nhigher
              if (b == f) basis(part,1,:,:,f)=transpose(edge_basis(:,start+1:start+nhigher))
              if (b == modulo(f,3)+1) basis(part,1+f,:,:,modulo(f+1,3)+1)=transpose(edge_basis(:,start+1:start+nhigher))
              if (b == modulo(f+1,3)+1) basis(part,1+f,:,:,modulo(f,3)+1)=-transpose(edge_basis(:,start+1:start+nhigher))
            end do
          end do
        end do
        weights_t=transpose(reshape(weights,[3*nbd,ncol]))
        call qa16_arm_gemm(int(8*nhigher,int64),ncol,3*nbd,basis,int(8*nhigher,int64),weights_t,ncol,moments(1,4,1), &
                           int(8*ncoeff,int64),0)
      end block
      return
    end if
    if (use_harmonics .and. nbd > 0) then
      call edge_harmonic_product(ncol,nbd,edge_basis,weights,p)
      call qa16_arm_dlp_edge_moments(ncol,p,moments)
      return
    end if
#elif defined(QUATAPPROX16_LINUX_X86)
    if (use_harmonics .and. nbd > 0) then
      call edge_harmonic_product(ncol,nbd,edge_basis,weights,p)
      call qa16_x86_dlp_edge_moments(ncol,p,moments)
      return
    end if
#endif
    allocate(p(edge_width,3,ncol))
    call dgemm('T','N',edge_width,int(3*ncol,int32),int(nbd,int32),1.0_real64,edge_basis,int(nbd,int32), &
               weights,int(nbd,int32),0.0_real64,p,edge_width)
    do j=1,ncol
      ! contract_direct_field's column blocks q0*f+qv x f, transposed.
      split(:,1)=p(:gradient_width,1,j)+p(gradient_width+1:2*gradient_width,2,j)+p(2*gradient_width+1:,3,j)
      split(:,2)=p(gradient_width+1:2*gradient_width,3,j)-p(2*gradient_width+1:,2,j)
      split(:,3)=p(2*gradient_width+1:,1,j)-p(:gradient_width,3,j)
      split(:,4)=p(:gradient_width,2,j)-p(gradient_width+1:2*gradient_width,1,j)
      moments(:,4:,j)=transpose(cmplx(split(:nhigher,:),split(nhigher+1:,:),real64))
    end do
  end subroutine

  ! Keep the original contraction order for extreme numerical ranges.
  subroutine contract_direct_field(m, nbd, edge_basis, at, field)
    integer(int64), intent(in) :: m, nbd
    real(real64), intent(in) :: edge_basis(nbd,edge_width)
    complex(real64), intent(in) :: at(4,ncoeff,m)
    real(real64), intent(out) :: field(nbd,3*m)
    real(real64), allocatable :: coefficients(:,:)
    real(real64) :: split(gradient_width,4)
    integer(int64) :: j
    integer(int32) :: rows, columns

    rows=int(nbd,int32)
    columns=int(3*m,int32)
    allocate(coefficients(edge_width,columns))
    do j=1,m
      split(:nhigher,:)=real(transpose(at(:,4:ncoeff,j)),real64)
      split(nhigher+1:,:)=aimag(transpose(at(:,4:ncoeff,j)))
      ! Each column block applies q0*f + q_vector cross f to one field component.
      coefficients(:gradient_width,j)=split(:,1)
      coefficients(gradient_width+1:2*gradient_width,j)=-split(:,4)
      coefficients(2*gradient_width+1:,j)=split(:,3)
      coefficients(:gradient_width,m+j)=split(:,4)
      coefficients(gradient_width+1:2*gradient_width,m+j)=split(:,1)
      coefficients(2*gradient_width+1:,m+j)=-split(:,2)
      coefficients(:gradient_width,2*m+j)=-split(:,3)
      coefficients(gradient_width+1:2*gradient_width,2*m+j)=split(:,2)
      coefficients(2*gradient_width+1:,2*m+j)=split(:,1)
    end do
    call dgemm('N','N',rows,columns,edge_width,1.0_real64,edge_basis,rows,coefficients,edge_width,0.0_real64,field,rows)
  end subroutine

  ! Degree-n gradients use only degree-(n-1) harmonics and orders p-1,p,p+1.
  ! Conjugate symmetry leaves 255 real modes in degrees 1:15. The supplied
  ! gradients must use the regular solid-harmonic basis and axis convention
  ! of qa16_solid_harmonics_r64 (as do the RRQ and on-the-fly gradient arrays).
  ! Standalone calls supply at. Fused calls supply tx and the fit instead.
  ! Order 0 serves DLP, SLP and SLPn, order 1 adds gradients.
  subroutine contract_harmonic_field(m, nbd, edge_basis, at, field, fields, tx, density, order, linear, gas, &
       edge_values, phi, constant)
    integer(int64), intent(in) :: m, nbd
    integer(int32), intent(in) :: fields
    real(real64), intent(in) :: edge_basis(nbd,edge_width)
    complex(real64), intent(in), optional, target :: at(4,ncoeff,m)
    real(real64), intent(out) :: field(nbd,*)
    real(real64), optional, intent(in) :: tx(3,m),density(4,136),edge_values(nbd,value_width)
    integer, optional, intent(in) :: order
    real(real64), optional, intent(out) :: linear(3,*),gas(*),phi(nbd,m,3),constant(3,m)
    integer, parameter :: low=4**2-1, nm=(nterms-4)**2, first(0:2)=[0,1,4]
    complex(real64), pointer :: packed(:,:,:)
    complex(real64), allocatable, target :: translated(:,:,:)
    real(real64), allocatable :: modes(:,:,:), basis(:,:,:), map(:,:), values(:,:)
    integer :: pass, axis, a, b, v, prev, i, offset, skip, sets, stride, ci, d, terms
    integer(int64) :: count, base, col
    integer :: top, last
    real(real64) :: scale, factor
    integer, parameter :: nharmonics=nterms*(nterms+1)/2-1
    integer(int32), parameter :: harmonic_width=nterms*nterms-1
    complex(real64), parameter :: imaginary_unit=(0.0_real64,1.0_real64), zero=(0.0_real64,0.0_real64)
    real(real64), allocatable :: coefficients(:,:)
    real(real64) :: dz(2:nterms,0:nterms), up(2:nterms,0:nterms), down(2:nterms,0:nterms)
    complex(real64) :: polynomial(4,nharmonics), vy(4), vz(4), q(4)
    integer :: n, p, source, h, upper, lower, k
    integer(int32) :: real_index(nharmonics), imag_index(nharmonics)
    integer(int64) :: j
    integer(int32) :: rows, columns

    rows=int(nbd,int32)
    sets=1
    count=m
    if (present(density)) then
      sets=first(order+1)
      count=nm+(order+1)*m
      allocate(translated(4,ncoeff,count),modes(nm,m,0:order))
#ifdef QUATAPPROX16_LINUX_X86
      call qa16_x86_translate(m,tx,density,translated,merge(1,0,present(edge_values)),0,order+1,modes)
#else
      call translate_batched(m,tx,density,translated,present(edge_values),.false.,modes)
#endif
      packed=>translated
    else
      packed=>at
    end if
    columns=int(fields*count,int32)
    allocate(coefficients(harmonic_width,columns),basis(max(1,rows),harmonic_width,0:sets-1))
    do n=2,nterms
      do p=0,n
        dz(n,p)=sqrt(real((n-p)*(n+p),real64))
        up(n,p)=0.5_real64*sqrt(real(max(0,(n-p)*(n-p-1)),real64))
        down(n,p)=0.5_real64*sqrt(real((n+p)*(n+p-1),real64))
        if (p == n) cycle
        source=n*(n+1)/2+n-p+1
        h=(n-1)*n/2+n-1-p
        ! Global x is the harmonic z axis: d_z H(n,-p)=sqrt(n*n-p*p) H(n-1,-p).
        if (p == 0) then
          real_index(h)=(n-1)**2
          imag_index(h)=0
        else
          real_index(h)=(n-1)**2+2*p-1
          imag_index(h)=real_index(h)+1
          basis(:nbd,imag_index(h),0)=edge_basis(:,nhigher+source-3)/dz(n,p)
        end if
        basis(:nbd,real_index(h),0)=edge_basis(:,source-3)/dz(n,p)
      end do
    end do
#ifdef QUATAPPROX16_LINUX_X86
    call qa16_x86_harmonic_pack(count,fields,nterms,packed,dz,up,down,real_index,imag_index,coefficients)
#else
    top=nterms
    do j=1,count
      if (present(density).and.j>nm) top=4
      last=top*(top+1)/2-1
      polynomial(:,:last)=zero
      do n=2,top
        do p=0,n
          source=n*(n+1)/2+n-p+1
          q=packed(:,source,j)
          if (p < n) then
            h=(n-1)*n/2+n-1-p
            polynomial(:,h)=polynomial(:,h)+dz(n,p)*[q(1),q(4),-q(3),-q(2)]
          end if
          if (p == 0) then
            ! The order-zero input harmonic and its gradients are real.
            q=real(q,real64)
            h=(n-1)*n/2+n-2
            polynomial(:,h)=polynomial(:,h)+2*up(n,0)* &
                 [-q(4)-imaginary_unit*q(3),q(1)+imaginary_unit*q(2),q(2)-imaginary_unit*q(1),-q(3)+imaginary_unit*q(4)]
          else
            vy=[-q(4),q(1),q(2),-q(3)]
            vz=[q(3),-q(2),q(1),-q(4)]
            if (p <= n-2) then
              upper=(n-1)*n/2+n-2-p
              polynomial(:,upper)=polynomial(:,upper)+up(n,p)*(vy-imaginary_unit*vz)
            end if
            lower=(n-1)*n/2+n-p
            polynomial(:,lower)=polynomial(:,lower)-down(n,p)*(vy+imaginary_unit*vz)
          end if
        end do
      end do
      do k=1,fields
        col=merge(4*(j-1)+k,(k-1)*count+j,fields==4)
        do h=1,last
          coefficients(real_index(h),col)=real(polynomial(k,h),real64)
          if (imag_index(h) > 0) coefficients(imag_index(h),col)=aimag(polynomial(k,h))
        end do
      end do
    end do
#endif
    if (.not.present(density)) then
      if (rows>0) call dgemm('N','N',rows,columns,harmonic_width,1.0_real64,basis,rows, &
           coefficients,harmonic_width,0.0_real64,field,rows)
      return
    end if

    ! Pass one uses grad H_q/(q-1).
    ! Seed the three constant first derivatives separately for the linear terms.
    allocate(map(nbd,nm))
    if (order>0) then
      basis(:,:,1:)=0
      basis(:,1,1)=1
      basis(:,2,2)=-half_sqrt2_basis
      basis(:,3,3)=half_sqrt2_basis
      do axis=1,3
        do n=2,nterms-1
          prev=(n-1)**2
          do k=0,2*n
            p=(k+1)/2
            h=n*n+k
            scale=1.0_real64/(n-1)
            if (axis==1) then
              if (p<n) basis(:,h,axis)=scale*dz(n,p)*basis(:,prev+k,0)
              cycle
            end if
            ! y uses the same real/imaginary part, z the opposite part.
            a=merge(1,0,p>0.and.mod(k,2)==0)
            b=merge(a,1-a,axis==2)
            if (p+1<n) then
              factor=scale*up(n,p)*merge(2,1,p==0)
              if (axis==3.and.a==0) factor=-factor
              basis(:,h,axis)=factor*basis(:,prev+2*p+1+b,0)
            end if
            if (p>1.or.(p==1.and.b==0)) then
              factor=scale*down(n,p)
              if (axis==2.or.a==0) factor=-factor
              basis(:,h,axis)=basis(:,h,axis)+factor*basis(:,prev+max(0,2*p-3+b),0)
            end if
          end do
        end do
      end do
    end if

    ! Columns 1:nm hold high-degree maps. The remaining columns are the
    ! translated low degrees for each pass. SLPn interleaves four components
    ! per target. The other kernels store one block per Cartesian component.
    stride=merge(4,1,fields==4)
    if (fields==4) sets=4
    do j=1,m
      do p=0,stride-1
        col=sets*(j-1)+p+1
        linear(:,col)=0
        gas(col)=0
        do k=1,2
          q=conjg(packed(:,k+1,nm+j))
          if (p>0) q=left_sign(:,p)*q(left_index(:,p))
          linear(:,col)=linear(:,col)+edge_field(q,linear_basis(:,k))
          gas(col)=gas(col)+real(sum(q(2:4)*linear_basis(:,k)),real64)
        end do
      end do
    end do
    ! The modes of degree equal to the derivative order give the constant field.
    do pass=0,order
      skip=(pass+1)**2-1
      do axis=first(pass),first(pass+1)-1
        do k=1,fields
          ci=merge(k,int((k-1)*count+1),fields==4)
          offset=ci+stride*(nm+pass*int(m))
          if (pass>0) then
            do j=1,m
              linear(k,sets*(j-1)+axis+1)=dot_product(basis(1,pass**2:skip,axis), &
                   coefficients(pass**2:skip,offset+j-1))
            end do
          end if
          if (nbd==0) cycle
          col=merge(k,int((k-1)*sets*m+axis+1),fields==4)
          ! For displacement degree d the edge degree is at most 15-d.
          do d=0,nterms-5,3
            terms=(nterms-d)**2-1-low
            call dgemm('N','N',rows,(d+3)**2-d*d,terms,1.0_real64,basis(1,low+1,axis),rows, &
                 coefficients(low+1,ci+d*d*stride),harmonic_width*stride,0.0_real64,map(1,d*d+1),rows)
          end do
          call dgemm('N','N',rows,int(m),nm,1.0_real64,map,rows,modes(1,1,pass),nm,0.0_real64,field(1,col),rows*sets)
          call dgemm('N','N',rows,int(m),low-skip,1.0_real64,basis(1,skip+1,axis),rows, &
               coefficients(skip+1,offset),harmonic_width*stride,1.0_real64,field(1,col),rows*sets)
        end do
      end do
    end do

    ! For SLP the second product uses harmonic values rather than gradients.
    if (present(edge_values)) then
      constant=real(packed(2:4,1,nm+1:),real64)
      gas(:m)=real(packed(1,1,nm+1:),real64)
      if (nbd==0) return
      allocate(values(value_width,count))
      do k=1,3
        values(:ncoeff-1,:nm)=real(packed(k+1,2:,:nm),real64)
        values(ncoeff:,:nm)=aimag(packed(k+1,2:,:nm))
        values(:low-1,nm+1:)=real(packed(k+1,2:low,nm+1:),real64)
        values(ncoeff:ncoeff+low-2,nm+1:)=aimag(packed(k+1,2:low,nm+1:))
        call dgemm('N','N',rows,nm,value_width,1.0_real64,edge_values,rows,values,value_width,0.0_real64,map,rows)
        call dgemm('N','N',rows,int(m),nm,1.0_real64,map,rows,modes,nm,0.0_real64,phi(1,1,k),rows)
        do i=0,ncoeff-1,ncoeff-1
          call dgemm('N','N',rows,int(m),low-1,1.0_real64,edge_values(1,i+1),rows,values(i+1,nm+1), &
               value_width,1.0_real64,phi(1,1,k),rows)
        end do
      end do
    end if
    if (order==0) return
    do j=1,m
      base=sets*(j-1)+1
      ! grad(gas) = -curl(linear)
      do v=1,3
        a=mod(v,3)+1
        b=mod(v+1,3)+1
        gas(base+v)=linear(a,base+b)-linear(b,base+a)
      end do
    end do
  end subroutine

  logical function needs_direct_field(m,nbd,at,edge_basis) result(direct)
    integer(int64), intent(in) :: m, nbd
    complex(real64), intent(in) :: at(4,ncoeff,m)
    real(real64), intent(in) :: edge_basis(nbd,edge_width)
    ! At order 16 the reduced coefficient is bounded by 64 times the
    ! largest input component. Leave room for 255 terms per dot product.
    real(real64), parameter :: lower=sqrt(tiny(1.0_real64)), upper=sqrt(huge(1.0_real64))/256.0_real64

#ifdef QUATAPPROX16_LINUX_X86
    direct=qa16_x86_extreme(m,int(ncoeff,int64),at,nbd*edge_width,edge_basis,lower,upper) /= 0
    return
#endif
    direct=any(extreme(real(at(:,4:ncoeff,:),real64))) .or. &
           any(extreme(aimag(at(:,4:ncoeff,:)))) .or. any(extreme(edge_basis))
  contains
    pure elemental logical function extreme(x)
      real(real64), intent(in) :: x
      extreme=abs(x)>upper .or. (x/=0.0_real64 .and. abs(x)<lower)
    end function
  end function


  pure function edge_field(q, f) result(field)
    complex(real64), intent(in) :: q(4), f(3)
    real(real64) :: field(3)
    ! Real part of q(1)*f + q(2:4) cross f, with q already conjugated.
    field(1)=real(q(1)*f(1)+q(3)*f(3)-q(4)*f(2),real64)
    field(2)=real(q(1)*f(2)-q(2)*f(3)+q(4)*f(1),real64)
    field(3)=real(q(1)*f(3)+q(2)*f(2)-q(3)*f(1),real64)
  end function

end module

module qa16_lap3d_mod
  ! The quatapprox16 Laplace DLP, SLP, SLPn and DLPn routines. Per source patch,
  ! qa16_build_closepanel_precomp_r64 sets up RRQ's close-panel frame, the fit
  ! matrix and, with if_lu, its factor, and the edge basis; per density,
  ! qa16_lap3ddlp_fit_r64 reuses the factor. With if_lu false the caller
  ! factors when it evaluates, with quaternion_factor. Translation and the
  ! edge integrands then give g1, g3 and
  ! gas at targets in that frame, for the SLPn in all four quaternion
  ! components and for the DLPn their target gradients, with g5; the caller
  ! combines them with the line weights and the solid angle (layerpot16's
  ! lp16_lap3ddlp_closepanel_r64, lp16_lap3dslp_closepanel_r64,
  ! lp16_lap3dslpn_closepanel_r64 and lp16_lap3ddlpn_closepanel_r64).
  use, intrinsic :: iso_fortran_env, only: real64, int64
  use quaternion_lu_mod, only: quaternion_factor
  use quaternion_density_fit_mod, only: qa16_lap3ddlp_fit_r64, qa16_lap3ddlp_build_matrix_r64, qa16_lap3d_fit_density_r64
  use quaternion_edge_integrands_mod, only: qa16_lap3ddlp_translate_edge_integrand_r64, qa16_lap3ddlpn_translate_edge_integrand_r64
  use quaternion_edge_integrands_mod, only: qa16_lap3dslp_translate_edge_integrand_r64, qa16_lap3dslpn_translate_edge_integrand_r64
#ifdef QUATAPPROX16_APPLE_ARM64
  use qa16_arm_mod, only: qa16_pack_pair => qa16_arm_pack_pair, qa16_fit_trace3 => qa16_arm_fit_trace3, &
                          qa16_sto_slpn_traces => qa16_arm_sto_slpn_traces
#elif defined(QUATAPPROX16_LINUX_X86)
  use qa16_x86_mod, only: qa16_pack_pair => qa16_x86_pack_pair, qa16_fit_trace3 => qa16_x86_fit_trace3, &
                          qa16_sto_slpn_traces => qa16_x86_sto_slpn_traces
#endif
#if defined(QUATAPPROX16_APPLE_ARM64) || defined(QUATAPPROX16_LINUX_X86)
  use quaternion_edge_integrands_mod, only: qa16_lap3ddlp_edge_translate_r64, qa16_lap3dslp_edge_translate_r64, &
                                            qa16_lap3ddlpn_edge_translate_r64
  use quaternion_edge_integrands_mod, only: qa16_lap3d_line_basis_r64, qa16_lap3dsdlp_line_moments_r64, &
                                            qa16_lap3ddlp_line_derivative_moments_r64
#endif
  use local_expansion_translation_mod, only: qa16_lap3ddlp_translate_r64, qa16_lap3dslp_translate_r64, &
                                             qa16_lap3ddlpn_translate_r64, qa16_solid_harmonics_r64, qa16_omegasdlp_r64
  use quaternion_edge_integrands_mod, only: qa16_lap3ddlp_edge_integrand_r64, qa16_lap3ddlp_pack_edge_basis_r64, &
                                            qa16_lap3ddlp_build_edge_gradients_r64, qa16_lap3dslp_edge_integrand_r64, &
                                            qa16_lap3ddlpn_edge_integrand_r64, qa16_build_tc_chialpha_r64, &
                                            qa16_lap3dsdlp_line_integrand_r64, qa16_lap3dslpn_line_r64, &
                                            qa16_lap3ddlp_line_derivatives_r64
  implicit none
  private
  public :: qa16_lap3ddlp_fit_r64, qa16_lap3ddlp_translate_r64, qa16_solid_harmonics_r64, qa16_lap3ddlp_build_matrix_r64
  public :: qa16_lap3ddlp_edge_integrand_r64, qa16_lap3ddlp_pack_edge_basis_r64, qa16_lap3ddlp_build_edge_gradients_r64
  public :: qa16_lap3dslp_translate_r64, qa16_lap3dslp_edge_integrand_r64
  public :: qa16_lap3ddlpn_translate_r64, qa16_lap3ddlpn_edge_integrand_r64
  public :: qa16_lap3ddlp_translate_edge_integrand_r64, qa16_lap3ddlpn_translate_edge_integrand_r64
  public :: qa16_lap3dslp_translate_edge_integrand_r64, qa16_lap3dslpn_translate_edge_integrand_r64
  public :: qa16_build_tc_chialpha_r64, qa16_omegasdlp_r64
  public :: qa16_build_closepanel_precomp_r64, qa16_lap3d_fit_density_r64
  public :: qa16_lap3dsdlp_line_integrand_r64, qa16_lap3dslpn_line_r64, qa16_lap3ddlp_line_derivatives_r64
#if defined(QUATAPPROX16_APPLE_ARM64) || defined(QUATAPPROX16_LINUX_X86)
  public :: qa16_pack_pair, qa16_fit_trace3, qa16_sto_slpn_traces
  public :: qa16_lap3ddlp_edge_translate_r64, qa16_lap3dslp_edge_translate_r64
  public :: qa16_lap3ddlpn_edge_translate_r64
  public :: qa16_lap3d_line_basis_r64, qa16_lap3dsdlp_line_moments_r64, qa16_lap3ddlp_line_derivative_moments_r64
#endif

  integer, parameter :: nterms=16, nsource=136, nfit=4*nsource, ncoeff=153

contains

  ! After RRQ's build_closepanel_precomp_r64, once per source patch. sx and sw
  ! are the 136 VR nodes and their area weights, r_vert the patch corners, sxbd
  ! and dsxbd the Gauss nodes of the three edges and d(node)/dt, all in global
  ! coordinates. The outputs, as the CUDA precompute gives them:
  !   frame        RRQ's close-panel frame, local = alpha*R*(x-c): R in
  !                column-major order, then c, then alpha;
  !   md           the fit matrix;
  !   lu, pivots   the quaternion factor of md^H that the fit reuses, with
  !                if_lu; left as they are without it;
  !   fm           RRQ's Fm: the 136 basis harmonics at the VR nodes,
  !                fm(node,k), which take the SLP fit d to the D-part density
  !                -fm*d;
  !   local_edge, local_deriv   the edge nodes and d(node)/dt in the frame;
  !   edge_basis, edge_values   the packed edge basis and packed edge values
  !                (qa16_lap3dslp_edge_integrand_r64) there.
  subroutine qa16_build_closepanel_precomp_r64(sx, sw, r_vert, nbd, sxbd, dsxbd, frame, md, if_lu, lu, pivots, fm, &
       local_edge, local_deriv, edge_basis, edge_values)
    real(real64), intent(in) :: sx(3,nsource), sw(nsource), r_vert(3,3)
    integer(int64), intent(in) :: nbd
    real(real64), intent(in) :: sxbd(3,nbd), dsxbd(3,nbd)
    logical, intent(in) :: if_lu
    real(real64), intent(out) :: frame(13), md(nfit,nfit), fm(nsource,nsource)
    real(real64), intent(inout) :: lu(nsource,nsource,4)
    integer, intent(inout) :: pivots(nsource)
    real(real64), intent(out) :: local_edge(3,nbd), local_deriv(3,nbd)
    real(real64), intent(out) :: edge_basis(nbd,6*(ncoeff-3)), edge_values(nbd,2*(ncoeff-1))
    real(real64), parameter :: offset_factor=1.25_real64
    real(real64) :: R(3,3), c(3), alpha
    real(real64) :: c0(3), u(3), v(3), e1(3), e3(3), lowest, sxt(3,nsource)
    complex(real64), allocatable :: fbd(:,:,:), f(:,:)
    integer :: info, k, l, p

    ! RRQ's frame (e3 along the flat-triangle normal, e1 toward r_vert(:,1),
    ! scale 1.25/sqrt(2 area)), centered at the corner centroid instead of the
    ! circumcenter. On obtuse triangles the circumcenter leaves the triangle:
    ! on cube-corner patches of a sphere cond(md) reached 2e18 there, and stays
    ! below 2e13 with the centroid.
    c0=sum(r_vert,dim=2)/3
    u=r_vert(:,2)-r_vert(:,1)
    v=r_vert(:,3)-r_vert(:,1)
    e3=[u(2)*v(3)-u(3)*v(2),u(3)*v(1)-u(1)*v(3),u(1)*v(2)-u(2)*v(1)]
    e3=e3/norm2(e3)
    e1=(r_vert(:,1)-c0)/norm2(r_vert(:,1)-c0)
    R(1,:)=e1
    R(2,:)=[e3(2)*e1(3)-e3(3)*e1(2),e3(3)*e1(1)-e3(1)*e1(3),e3(1)*e1(2)-e3(2)*e1(1)]
    R(3,:)=e3
    alpha=offset_factor/sqrt(2*sum(sw))
    ! As RRQ, lower the origin until every node lies above the local xy-plane.
    lowest=minval(matmul(e3,sx-spread(c0,2,nsource)))
    c=c0-offset_factor*max(0.0_real64,-lowest)*e3

    frame=[reshape(R,[9]),c,alpha]

    sxt=alpha*matmul(R,sx-spread(c,2,nsource))
    call qa16_lap3ddlp_build_matrix_r64(sxt,md)
    allocate(f((nterms+1)**2,nsource))
    call qa16_solid_harmonics_r64(int(nsource,int64),sxt,f)
    do l=1,nterms
      do p=1,l
        fm(:,l*(l-1)/2+p)=aimag(f(l*l+l+p+1,:))
      end do
    end do
    deallocate(f)
    if (if_lu) then
      ! The factor of md^H, for Q=X*i+Y*j+Z*k, as qa16_lap3ddlp_fit_r64 forms it.
      lu(:,:,1)=0
      do k=1,3
        lu(:,:,k+1)=-transpose(md(k*nsource+1:(k+1)*nsource,:nsource))
      end do
      call quaternion_factor(nsource,lu,pivots,info)
      if (info /= 0) error stop 'quatapprox16: DLP factorization failed'
    end if

    local_edge=alpha*matmul(R,sxbd-spread(c,2,nbd))
    local_deriv=alpha*matmul(R,dsxbd)
    allocate(fbd(3,ncoeff,nbd))
    call qa16_lap3ddlp_build_edge_gradients_r64(nbd,local_edge,fbd)
    call qa16_lap3ddlp_pack_edge_basis_r64(nbd,fbd,edge_basis)
    ! The order -l..0 harmonics of degrees 1:16, rows 2:ncoeff of at.
    allocate(f((nterms+1)**2,nbd))
    call qa16_solid_harmonics_r64(nbd,local_edge,f)
    do l=1,nterms
      k=l*(l+1)/2
      edge_values(:,k:k+l)=transpose(real(f(l*l+1:l*l+l+1,:),real64))
      edge_values(:,ncoeff-1+k:ncoeff-1+k+l)=transpose(aimag(f(l*l+1:l*l+l+1,:)))
    end do
  end subroutine
end module
