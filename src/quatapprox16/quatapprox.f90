! The quaternion approximation of a layer potential's density on one patch, and its integrals over the patch's edges.
!
! On a patch with unit normal n, for a target x and r = y-x, the quaternion product
!   C[q](x) = 1/(4 pi) int r n q / |r|^3 dS
! holds the Laplace layers: its scalar part is -D[sigma] for q=sigma, its vector part grad S[sigma] for q=sigma n.
!
! 1. Fit. In a frame of the patch the density is matched at the VR nodes by the gradients of solid harmonics h_k,
!      q(y) = sum_k grad(Im h_k)(y) a_k,   k = 1:p(p+1)/2, as many as nodes.
!    This q is a left monogenic field, so that Stokes' theorem applies.
! 2. Edges. Moved to the target, q(x+r) is a polynomial in r whose integral over the patch is one over its closed edge,
!    with line weights 1/|r|, 1/|r|^3 (linepot16) times the field on the edge, plus q(x) times the solid angle omega
!    (solidangle16). By parts the 1/|r|^3 term becomes one in 1/|r|.
! 3. For a matrix the same steps run transposed: the weights are carried back to moments of the a_k, and these through
!    the transposed fit to the nodes.
!
! p = 16, 8 or 4 with 136, 36 or 10 nodes. One name serves all orders, and the sizes or the number of a kernel tell which.
! Each routine first asks for its platform's tuned kernel, `if (qa16_...(...) == 0) return`, and goes on with the plain
! code where there is none. Those kernels are in apple_arm64/, linux_x86/ and portable/, the tables of an order in
! orders/. Order 8 is vector code in C throughout (portable/fit_vr8.c, edges_vr8.c).
module quatapprox
  use, intrinsic :: iso_fortran_env, only: real64, int32, int64
  use, intrinsic :: iso_c_binding, only: c_bool
  use, intrinsic :: ieee_arithmetic, only: ieee_fma
  use qa16_kernels_mod
  use qa4_kernels_mod
  use vr16_mod
  use quaternion_gmres_mod, only: quaternion_gmres_quadratic, quaternion_gmres_quadratic_slpn
  ! The translations and forward edge integrands that layerpot16 puts together, in orders/vr16.f90.
  use local_expansion_translation_mod, only: harmonic_recurrence, solid_harmonics, qa_omegasdlp_r64 => qa16_omegasdlp_r64, &
       qa_lap3ddlp_translate_r64 => qa16_lap3ddlp_translate_r64, qa_lap3dslp_translate_r64 => qa16_lap3dslp_translate_r64, &
       qa_lap3ddlpn_translate_r64 => qa16_lap3ddlpn_translate_r64
  use quaternion_edge_integrands_mod, only: contract_direct_field_transposed, edge_harmonic_product, edge_moments, &
       qa16_lap_line_integrand, qa16_slpn_line, qa16_dlp_line_derivatives, &
       qa16_lap3ddlp_translate_edge_integrand_r64, qa16_lap3dslp_translate_edge_integrand_r64, &
       qa16_lap3dslpn_translate_edge_integrand_r64, qa16_lap3ddlpn_translate_edge_integrand_r64, &
       qa_lap3ddlp_edge_integrand_r64 => qa16_lap3ddlp_edge_integrand_r64, &
       qa_lap3dslp_edge_integrand_r64 => qa16_lap3dslp_edge_integrand_r64, &
       qa_lap3ddlpn_edge_integrand_r64 => qa16_lap3ddlpn_edge_integrand_r64
  use qa8_lap3d_mod, qa_lap3ddlp_fit_order_r64 => qa8_lap3ddlp_fit_order_r64
  use qa8_sto3d_mod, qa_sto3d_fit => qa8_sto3d_fit, qa_sto3d_fit_map => qa8_sto3d_fit_map, &
       qa_sto3d_build_fit_map_r64 => qa8_sto3d_build_fit_map_r64, &
       qa_sto3d_translate_edge_integrand_r64 => qa8_sto3d_translate_edge_integrand_r64
  use qa4_gemm_mod
  use qa4_lap3d_mod, only: order4_tables, qa_lap3d_fit_nodes => qa4_lap3d_fit_nodes
  implicit none
  private
  ! The patch and the fit.
  public :: qa_build_closepanel_precomp_r64, qa_solid_harmonics_r64
  public :: qa_lap3ddlp_build_matrix_r64, qa_lap3ddlp_fit_r64, qa_lap3d_fit_density_r64
  public :: qa_lap3ddlp_fit_order_r64, qa_lap3ddlp_build_fit_r64, qa_lap3dslp_build_fit_r64, qa_lap3dslpn_build_fit_r64
  public :: qa_lap3ddlp_build_fit_map_r64, qa_lap3d_build_fit_r64, qa_lap3d_fit_nodes
  public :: qa_fit_trace3, qa_sto_slpn_traces
  public :: qa_sto3d_fit, qa_sto3d_fit_map, qa_sto3d_build_fit_r64, qa_sto3d_build_fit_map_r64
  ! The potential of one density from its edges.
  public :: qa_lap3ddlp_build_edge_gradients_r64, qa_lap3ddlp_pack_edge_basis_r64
  public :: qa_lap3dsdlp_line_integrand_r64, qa_lap3dslpn_line_r64, qa_lap3ddlp_line_derivatives_r64
  public :: qa_lap3ddlp_translate_edge_integrand_r64, qa_lap3dslp_translate_edge_integrand_r64
  public :: qa_lap3dslpn_translate_edge_integrand_r64, qa_lap3ddlpn_translate_edge_integrand_r64
  public :: qa_lap3ddlpnn_translate_edge_integrand_r64, qa_sto3d_translate_edge_integrand_r64
  public :: qa_lap3ddlp_edge_integration_r64, qa_lap3dslp_edge_integration_r64, qa_lap3dslpn_edge_integration_r64
  public :: qa_lap3ddlpn_edge_integration_r64, qa_lap3ddlpnn_edge_integration_r64, qa_sto3d_edge_integration_r64
  public :: qa_lap3ddlp_translate_r64, qa_lap3dslp_translate_r64, qa_lap3ddlpn_translate_r64
  public :: qa_lap3ddlp_edge_integrand_r64, qa_lap3dslp_edge_integrand_r64, qa_lap3ddlpn_edge_integrand_r64
  ! The rows of a matrix from its edges.
  public :: qa_lap3d_line_basis_r64, qa_lap3dsdlp_line_moments_r64, qa_lap3ddlp_line_derivative_moments_r64
  public :: qa_lap3ddlp_edge_translate_r64, qa_lap3dslp_edge_translate_r64, qa_lap3dslpn_edge_translate_r64
  public :: qa_lap3ddlpn_edge_translate_r64, qa_lap3ddlpnn_edge_translate_r64, qa_sto3d_edge_translate_r64
  public :: qa_build_tc_chialpha_r64, qa_omegasdlp_r64
  ! Quaternion linear algebra.
  public :: quaternion_factor, quaternion_solve, quaternion_solve_adjoint, quaternion_gmres_quadratic
  public :: qa_gemm, qa_paired_gemm, qa_pack_pair
  ! Call once before starting threads at order 4.
  public :: order4_tables
  ! For the tests, whose order-4 arguments look like order 16's.
  public :: qa4_lap3ddlp_build_matrix_r64, qa4_lap3ddlp_fit_r64
  ! For layerpot16, whose weights are w(node,edge,target).
  public :: qa16_lap3ddlp_edge_translate_r64, qa16_lap3dslp_edge_translate_r64

  ! sigma is the scalar density at the VR nodes, or sigma(:,1:4) the four
  ! quaternion components of a density (RRQ's SLP fits [0; sigma*n] and -F*d).
  ! sigma(m,nsource,4) with transposed=.true. solves md^T*a(j,:,:)=sigma(j,:,:)
  ! for m targets instead, RRQ's MD'\Oadd for the correction rows: sigma holds
  ! each target's moments of the 4*136 coefficients, in the fit's order.
  interface qa_lap3ddlp_fit_r64
    procedure fit_scalar, fit_quaternion, fit_transposed
  end interface
  ! qa_lap3ddlp_build_matrix_r64(sx, md) is RRQ's MD at the 136 VR nodes;
  ! qa_lap3ddlp_build_matrix_r64(m, x, md) is the same matrix at any m points
  ! x in the patch frame, md(4*m,4*136), RRQ's Mmatrix from l3dtavecevalmat_r64
  ! at its points. Rows c*m+1:(c+1)*m give component c (scalar, i, j, k) of the
  ! extension Q=sum grad(Im h_k)*a_k, so md times reshape(transpose(a),[4*136])
  ! evaluates the fitted extension at x. Its vector part is in the frame's axes.
  interface qa_lap3ddlp_build_matrix_r64
    procedure build_matrix_nodes, build_matrix_points
  end interface
  ! After RRQ's build_tc_chialpha_r64, for the correction rows: the transposes
  ! of the edge integrands with their line weights (build_tc_chialpha), and of
  ! the DLPn's with the 1/R^5 weights as well (build_tc_chialpha_grad).
  interface qa_build_tc_chialpha_r64
    procedure build_tc_chialpha, build_tc_chialpha_grad
  end interface

  ! The fit of a density in one call: order 8 for nc quaternion densities, order 4 for a scalar one.
  interface qa_lap3ddlp_build_fit_r64
    procedure qa8_lap3ddlp_build_fit_r64, qa4_lap3ddlp_build_fit_r64
  end interface
  interface qa_lap3dslp_build_fit_r64
    procedure qa8_lap3dslp_build_fit_r64
  end interface
  interface qa_sto3d_build_fit_r64
    procedure qa8_sto3d_build_fit_r64, qa4_sto3d_build_fit_r64
  end interface
  ! The edge integrals of one density at the targets.
  interface qa_lap3ddlp_translate_edge_integrand_r64
    procedure qa16_lap3ddlp_translate_edge_integrand_r64, qa8_lap3ddlp_translate_edge_integrand_r64
  end interface
  interface qa_lap3dslp_translate_edge_integrand_r64
    procedure qa16_lap3dslp_translate_edge_integrand_r64, qa8_lap3dslp_translate_edge_integrand_r64
  end interface
  interface qa_lap3dslpn_translate_edge_integrand_r64
    procedure qa16_lap3dslpn_translate_edge_integrand_r64, qa8_lap3dslpn_translate_edge_integrand_r64
  end interface
  interface qa_lap3ddlpn_translate_edge_integrand_r64
    procedure qa16_lap3ddlpn_translate_edge_integrand_r64, qa8_lap3ddlpn_translate_edge_integrand_r64
  end interface
  interface qa_lap3ddlpnn_translate_edge_integrand_r64
    procedure qa8_lap3ddlpnn_translate_edge_integrand_r64
  end interface
  interface qa_lap3ddlp_edge_integrand_r64
    procedure edge_integrand_raw
  end interface
  ! The rows of the matrix at the targets.
  interface qa_lap3ddlp_edge_translate_r64
    procedure qa16_lap3ddlp_edge_translate_r64, qa8_lap3ddlp_edge_translate_r64
  end interface
  interface qa_lap3dslp_edge_translate_r64
    procedure qa16_lap3dslp_edge_translate_r64, qa8_lap3dslp_edge_translate_r64
  end interface
  interface qa_lap3dslpn_edge_translate_r64
    procedure qa8_lap3dslpn_edge_translate_r64
  end interface
  interface qa_lap3ddlpn_edge_translate_r64
    procedure qa16_lap3ddlpn_edge_translate_r64, qa8_lap3ddlpn_edge_translate_r64
  end interface
  interface qa_lap3ddlpnn_edge_translate_r64
    procedure qa8_lap3ddlpnn_edge_translate_r64
  end interface
  interface qa_sto3d_edge_translate_r64
    procedure qa8_sto3d_edge_translate_r64, qa4_sto3d_edge_translate_r64
  end interface
  ! c = a b. The integer kind of the sizes tells which.
  interface qa_gemm
    procedure qa8_gemm, qa4_gemm_r64
  end interface
  ! c = a P for the rule P of a mid level, by its even and odd halves.
  interface qa_paired_gemm
    procedure qa8_paired_gemm
  end interface

  ! Panel width of quaternion_factor and unknowns per block of quaternion_solve.
  integer, parameter :: default_block_size=12
  ! Each column lists the right component and sign in C -= A*B for one output component.
  integer, parameter :: right_component(4,4)=reshape([1,2,3,4, 2,1,4,3, 3,4,1,2, 4,3,2,1],[4,4])
  real(real64), parameter :: update_sign(4,4)=reshape([ &
       -1.0_real64, 1.0_real64, 1.0_real64, 1.0_real64, &
       -1.0_real64,-1.0_real64,-1.0_real64, 1.0_real64, &
       -1.0_real64, 1.0_real64,-1.0_real64,-1.0_real64, &
       -1.0_real64,-1.0_real64, 1.0_real64,-1.0_real64],[4,4])

  interface
    subroutine dgemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
      import :: int32, real64
      character(len=1), intent(in) :: transa, transb
      integer(int32), intent(in) :: m, n, k, lda, ldb, ldc
      real(real64), intent(in) :: alpha, beta, a(lda,*), b(ldb,*)
      real(real64), intent(inout) :: c(ldc,*)
    end subroutine
  end interface

contains

  ! ======== The patch: its frame, fit matrix and edge basis ========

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
  !                (qa_lap3dslp_edge_integrand_r64) there.
  subroutine qa_build_closepanel_precomp_r64(sx, sw, r_vert, nbd, sxbd, dsxbd, frame, md, if_lu, lu, pivots, fm, &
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
    call qa_lap3ddlp_build_matrix_r64(sxt,md)
    allocate(f((nterms+1)**2,nsource))
    call qa_solid_harmonics_r64(int(nsource,int64),sxt,f)
    do l=1,nterms
      do p=1,l
        fm(:,l*(l-1)/2+p)=aimag(f(l*l+l+p+1,:))
      end do
    end do
    deallocate(f)
    if (if_lu) then
      ! The factor of md^H, for Q=X*i+Y*j+Z*k, as qa_lap3ddlp_fit_r64 forms it.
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
    call qa_lap3ddlp_build_edge_gradients_r64(nbd,local_edge,fbd)
    call qa_lap3ddlp_pack_edge_basis_r64(nbd,fbd,edge_basis)
    ! The order -l..0 harmonics of degrees 1:16, rows 2:ncoeff of at.
    allocate(f((nterms+1)**2,nbd))
    call qa_solid_harmonics_r64(nbd,local_edge,f)
    do l=1,nterms
      k=l*(l+1)/2
      edge_values(:,k:k+l)=transpose(real(f(l*l+1:l*l+l+1,:),real64))
      edge_values(:,ncoeff-1+k:ncoeff-1+k+l)=transpose(aimag(f(l*l+1:l*l+l+1,:)))
    end do
  end subroutine

  ! The regular solid harmonics h(l,p)=r^l P(l,p) exp(i p phi) of degrees 0:nterms at the points x, mode l*l+l+p+1, and
  ! their gradients in df. The polar axis is x. With w=y+i z they follow from
  !   h(p,p) = -sqrt((2p-1)/(2p)) w h(p-1,p-1),
  !   h(n,p) = [(2n-1) x h(n-1,p) - sqrt((n+p-1)(n-p-1)) r^2 h(n-2,p)]/sqrt((n-p)(n+p)),  h(n,-p) = conjg h(n,p),
  ! and the gradients from the same recurrence differentiated (solid_harmonics).
  subroutine qa_solid_harmonics_r64(n, x, f, df)
    integer(int64), intent(in) :: n
    real(real64), intent(in) :: x(3,n)
    complex(real64), intent(out) :: f(nmodes,n)
    complex(real64), intent(out), optional :: df(3,nmodes,n)
    real(real64) :: first(0:nterms,0:nterms), second(0:nterms,0:nterms)
    complex(real64) :: harmonics(0:nterms,-nterms:nterms), gradients(3,0:nterms,-nterms:nterms)
    integer(int64) :: point
    integer :: l, lo, hi

    if (.not.present(df)) then
      if (qa16_solid_harmonics(n,x,f) == 0) return
    end if
    call harmonic_recurrence(first,second)
    do point=1,n
      if (present(df)) then
        call solid_harmonics(x([2,3,1],point),first,second,harmonics,gradients)
      else
        call solid_harmonics(x([2,3,1],point),first,second,harmonics)
      end if
      do l=0,nterms
        lo=l*l+1
        hi=(l+1)**2
        f(lo:hi,point)=harmonics(l,-l:l)
        if (present(df)) df(:,lo:hi,point)=gradients([3,1,2],l,-l:l)
      end do
    end do
  end subroutine

  subroutine build_matrix_nodes(sx, md)
    real(real64), intent(in) :: sx(3,nsource)
    real(real64), intent(out) :: md(nfit,nfit)

    if (qa16_build_matrix(sx,md) == 0) return
    call build_matrix_points(int(nsource,int64),sx,md)
  end subroutine

  subroutine build_matrix_points(m, x, md)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: x(3,m)
    real(real64), intent(out) :: md(4*m,nfit)
    complex(real64), allocatable :: f(:,:), df(:,:,:)
    integer :: l, p, k, mode

    allocate(f(nmodes,m),df(3,nmodes,m))
    call qa_solid_harmonics_r64(m,x,f,df)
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

  subroutine qa_lap3ddlp_build_edge_gradients_r64(nbd, sxbd, fbd)
    integer(int64), intent(in) :: nbd
    real(real64), intent(in) :: sxbd(3,nbd)
    complex(real64), intent(out) :: fbd(3,ncoeff,nbd)
    complex(real64), allocatable :: f(:,:), df(:,:,:)
    integer :: l, mode, first

    if (qa16_edge_gradients(nbd,sxbd,fbd) == 0) return
    allocate(f(nmodes,nbd),df(3,nmodes,nbd))
    call qa_solid_harmonics_r64(nbd,sxbd,f,df)
    do l=0,nterms
      ! Copy the contiguous nonpositive-order modes for each degree.
      mode=l*l+1
      first=l*(l+1)/2+1
      fbd(:,first:first+l,:)=df(:,mode:mode+l,:)
    end do
  end subroutine

  subroutine qa_lap3ddlp_pack_edge_basis_r64(nbd, fbd, edge_basis)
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

  ! ======== The fit ========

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
  ! qa_build_closepanel_precomp_r64 keeps, so a fit only solves. Without them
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
    low=0.0_real64
    if (qa16_compensated_residual(nfit,nsource,md,x,high) /= 0) then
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
    end if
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

  ! Fit Q*a=density for one patch, Q being md's quaternion matrix. With slp, d
  ! returns that fit and a the fit of -fm*d. A platform whose LU is the cheaper one
  ! solves with the LU of Q, and so does every platform when regular is false. Otherwise GMRES is tried
  ! on nearly flat patches, with the adjoint LU as the fallback. corner and sx
  ! are the vertices and nodes in the patch frame, whose map from the
  ! equilateral simplex is upper triangular. scalar means density(:,2:4)=0.
  subroutine qa_lap3d_fit_density_r64(md,density,scalar,regular,slp,corner,sx,refxy,poly2,zref_inv,dxi,deta, &
                                        fm,lu,pivots,d,a,info)
    real(real64), intent(in) :: md(nfit,nfit), density(nsource,4), corner(3,3), sx(3,nsource)
    logical, intent(in) :: scalar, regular, slp
    real(real64), intent(in) :: refxy(2,nsource), poly2(nsource,6), zref_inv(nsource,nsource)
    real(real64), intent(in) :: dxi(nsource,nsource), deta(nsource,nsource), fm(nsource,nsource)
    real(real64), intent(out) :: lu(nsource,nsource,4), a(4,nsource)
    real(real64), intent(inout) :: d(4,nsource)
    integer, intent(out) :: pivots(nsource), info
    real(real64), parameter :: eps_max=0.15_real64, tail_max=0.010_real64, tol=1.e-14_real64
    integer, parameter :: cap=32
    real(real64) :: rhs(nsource,4), disp(3,nsource), delta2(3,nsource), ainv(2,2), aff(2,2), proj(3,6)
    real(real64) :: smin, smax, eps, tail, damping, relres, x, y, z
    integer :: ncorr, steps, fit_info, k, i
    logical :: forward, try_gmres, factored

    info=0
    forward=.not.(qa16_use_gmres.and.regular)
    try_gmres=.false.
    if (.not.forward) then
      x=(2*corner(1,1)-corner(1,2)-corner(1,3))/3
      y=(corner(1,2)-corner(1,3))/sqrt(3._real64)
      z=(corner(2,2)-corner(2,3))/sqrt(3._real64)
      smax=(hypot(x+z,y)+hypot(x-z,y))/2
      if (x>0.and.z>0.and.smax>0) then
        smin=x*z/smax
        aff=reshape([x,0._real64,y,z],[2,2])
        disp=sx
        disp(:2,:)=disp(:2,:)-matmul(aff,refxy)
        eps=sqrt(maxval(sum(disp**2,dim=1)))/smin
        if (eps<=eps_max) then
          proj=matmul(disp,poly2)
          delta2=matmul(proj,transpose(poly2))
          tail=sqrt(maxval(sum((disp-delta2)**2,dim=1)))/smin
          if (tail<=tail_max) then
            ainv=reshape([1/x,0._real64,-y/(x*z),1/z],[2,2])
            if (eps<0.078_real64) then
              ncorr=merge(0,1,eps<1.e-13_real64)
              damping=1/(1+49*eps**2)
            else
              ncorr=2
              damping=0.5_real64/(1+16*eps**2)
            end if
            try_gmres=.true.
          end if
        end if
      end if
    end if

    rhs=density
    factored=.false.
    do k=1,merge(2,1,slp)
      if (k==2) then
        d=a
        call dgemm('N','T',nsource,4,nsource,-1._real64,fm,nsource,d,4,0._real64,rhs,nsource)
      end if
      if (try_gmres) then
        if (scalar) then
          call quaternion_gmres_quadratic(md,rhs,a,zref_inv,dxi,deta,ainv,delta2,damping,ncorr,tol,cap,steps,relres,fit_info)
        else
          call quaternion_gmres_quadratic_slpn(md,rhs,a,zref_inv,dxi,deta,ainv,delta2,damping,ncorr,tol,cap,steps,relres,fit_info)
        end if
        if (fit_info==0) cycle
        try_gmres=.false.
      end if
      if (.not.factored) then
        lu(:,:,1)=0
        do i=1,3
          if (forward) then
            lu(:,:,i+1)=md(i*nsource+1:(i+1)*nsource,:nsource)
          else
            lu(:,:,i+1)=-transpose(md(i*nsource+1:(i+1)*nsource,:nsource))
          end if
        end do
        call quaternion_factor(nsource,lu,pivots,info)
        if (info/=0) return
        factored=.true.
      end if
      if (forward) then
        call quaternion_solve(nsource,1,lu,pivots,rhs)
        a=transpose(rhs)
      else
        call fit_quaternion(md,rhs,a,lu,pivots)
      end if
    end do
  end subroutine

  ! The three scalar traces f_j = -sum_k vec(a_kj).grad Im h_k, h_k of degree n and order p, k=n(n-1)/2+p: their
  ! gradients at the VR nodes, grad(:,b,j)=d f_j/dx_b, and their values at the points x after them. A derivative
  ! lowers the degree,
  !   d/dx h(n,p) = A h(n-1,p),  d/dy h(n,p) = U h(n-1,p+1) - D h(n-1,p-1),  d/dz h(n,p) = -i [U h(n-1,p+1) + D h(n-1,p-1)],
  !   A = sqrt((n-p)(n+p)),  U = sqrt((n-p)(n-p-1))/2,  D = sqrt((n+p)(n+p-1))/2,
  ! so the second derivatives are gradients of degree n-1.
  subroutine qa_fit_trace3(m,x,a,grad,values)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: x(3,m), a(4,nsource,3)
    real(real64), intent(out) :: grad(nsource,3,3), values(m-nsource,3)
    complex(real64), allocatable :: f(:,:), df(:,:,:)
    real(real64) :: up, down, axial
    integer :: n, p, k, mode, low, b, j

    if (qa16_fit_trace3(m,x,a,grad,values) == 0) return
    allocate(f(nmodes,m),df(3,nmodes,m))
    call qa_solid_harmonics_r64(m,x,f,df)
    grad=0
    values=0
    do n=1,nterms
      do p=1,n
        k=n*(n-1)/2+p
        mode=n*n+n+p+1
        low=(n-1)**2+n+p                   ! h(n-1,p), where p<n
        axial=sqrt(real((n-p)*(n+p),real64))
        up=0.5_real64*sqrt(real((n-p)*(n-p-1),real64))
        down=0.5_real64*sqrt(real((n+p)*(n+p-1),real64))
        do j=1,3
          values(:,j)=values(:,j)-matmul(a(2:,k,j),aimag(df(:,mode,nsource+1:)))
          do b=1,3
            grad(:,b,j)=grad(:,b,j)+down*(a(3,k,j)*aimag(df(b,low-1,:nsource))+a(4,k,j)*real(df(b,low-1,:nsource),real64))
            if (p<n) grad(:,b,j)=grad(:,b,j)-axial*a(2,k,j)*aimag(df(b,low,:nsource))
            if (p+1<n) grad(:,b,j)=grad(:,b,j)-up*(a(3,k,j)*aimag(df(b,low+1,:nsource)) &
                                                   -a(4,k,j)*real(df(b,low+1,:nsource),real64))
          end do
        end do
      end do
    end do
  end subroutine

  ! The same for the 4*nsource fits of the Stokes SLPn matrix at once. info=0 on success.
  integer function qa_sto_slpn_traces(nedge,x,a,grad,values) result(info)
    integer, intent(in) :: nedge
    real(real64), intent(in) :: x(3,nsource+nedge), a(4,nsource,nfit)
    real(real64), intent(out) :: grad(nsource,3,nfit), values(nedge,nfit)
    real(real64) :: three(4,nsource,3), g(nsource,3,3), v(nedge,3)
    integer :: col, last

    info=qa16_sto_slpn_traces(nedge,x,a,grad,values)
    if (info == 0) return
    do col=1,nfit,3
      last=min(col+2,nfit)
      three=0
      three(:,:,:last-col+1)=a(:,:,col:last)
      call qa_fit_trace3(int(nsource+nedge,int64),x,three,g,v)
      grad(:,:,col:last)=g(:,:,:last-col+1)
      values(:,col:last)=v(:,:last-col+1)
    end do
    info=0
  end function

  ! ======== The edges: the potential of one density ========

  ! Scalar DLP, or SLP with its first fit d, as one integrand g1 for the 1/R
  ! weights. The 1/R^3 term is integrated by parts, so the edges must form a
  ! closed curve. nbd must be a multiple of four.
  subroutine qa_lap3dsdlp_line_integrand_r64(m, tx, nbd, sxbd, dsxbd, edge_basis, a, g1, g_asvestas, d)
    integer(int64), intent(in) :: m, nbd
    real(real64), intent(in) :: tx(3,m), sxbd(3,nbd), dsxbd(3,nbd), edge_basis(nbd,edge_width), a(4,136)
    real(real64), intent(out) :: g1(nbd,m), g_asvestas(m)
    real(real64), intent(in), optional :: d(4,136)

    if (qa16_lap_line_integrand(m,tx,nbd,sxbd,dsxbd,edge_basis,a,g1,g_asvestas,d) /= 0) &
      error stop 'quatapprox16: invalid edge size or no memory for the line integrand'
  end subroutine

  ! SLPn in the local frame from the 1/R weights w1 alone, before the factor
  ! 1/(4*pi). The edges must close, as for qa_lap3dsdlp_line_integrand_r64.
  subroutine qa_lap3dslpn_line_r64(m, tx, nbd, sxbd, dsxbd, edge_basis, a, w1, omega, grad)
    integer(int64), intent(in) :: m, nbd
    real(real64), intent(in) :: tx(3,m), sxbd(3,nbd), dsxbd(3,nbd), edge_basis(nbd,edge_width), a(4,136)
    real(real64), intent(in) :: w1(nbd,m), omega(m)
    real(real64), intent(out) :: grad(3,m)

    if (qa16_slpn_line(m,tx,nbd,sxbd,dsxbd,edge_basis,a,w1,omega,grad) /= 0) &
      error stop 'quatapprox16: invalid edge size or no memory for the SLPn line integral'
  end subroutine

  ! Gradient (order=1) or Hessian (order=2, xx xy xz yy yz zz) of the scalar
  ! DLP in the local frame, before the factor -1/(4*pi). w and the solid-angle
  ! derivatives come from linepot_lap3ddlp_line_weights_r64.
  subroutine qa_lap3ddlp_line_derivatives_r64(m, tx, nbd, sxbd, dsxbd, edge_basis, a, order, w, omega, &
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

  ! qa_lap3ddlp_edge_integrand_r64 from the unpacked edge gradients fbd.
  subroutine edge_integrand_raw(m, tx, nbd, sxbd, dsxbd, fbd, at, g1, g3, g_asvestas)
    integer(int64), intent(in) :: m, nbd
    real(real64), intent(in) :: tx(3,m), sxbd(3,nbd), dsxbd(3,nbd)
    complex(real64), intent(in) :: fbd(3,ncoeff,nbd), at(4,ncoeff,m)
    real(real64), intent(out) :: g1(nbd,m), g3(nbd,m), g_asvestas(m)
    real(real64), allocatable :: edge_basis(:,:)

    if (m <= 0) return
    allocate(edge_basis(nbd,edge_width))
    call qa_lap3ddlp_pack_edge_basis_r64(nbd,fbd,edge_basis)
    call qa_lap3ddlp_edge_integrand_r64(m,tx,nbd,sxbd,dsxbd,edge_basis,at,g1,g3,g_asvestas)
  end subroutine

  ! ======== The edges: the rows of a matrix ========

  ! The real harmonics of degrees 1:16 at the edge nodes in basis(:,:,2) and
  ! their derivatives along the edge in basis(:,:,1), once per panel. Columns
  ! follow edge_harmonic_product: order zero, then real/imaginary pairs.
  subroutine qa_lap3d_line_basis_r64(nbd, dsxbd, edge_basis, edge_values, basis)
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

  ! qa16_lap3ddlp_edge_translate_r64, or with chi qa16_lap3dslp_edge_translate_r64,
  ! with the 1/R^3 term integrated by parts: b.phi/R^3 becomes r.dphi/ds/R on a
  ! closed curve. Only the 1/R weights w1 enter. basis is from
  ! qa_lap3d_line_basis_r64.
  subroutine qa_lap3dsdlp_line_moments_r64(m, tx, nbd, sxbd, dsxbd, basis, w1, omega, alpha, chi, apply)
    integer(int64), intent(in) :: m, nbd
    real(real64), intent(in) :: tx(3,m), sxbd(3,nbd), dsxbd(3,nbd), basis(nbd,nmodes-1,2), w1(nbd,m), omega(m)
    real(real64), intent(out) :: alpha(m,136,4)
    real(real64), intent(out), optional :: chi(m,136,4)
    logical(c_bool), intent(in), optional :: apply
    real(real64), allocatable :: weights(:,:,:,:), product(:,:,:), pair(:,:,:,:), lambda(:,:,:)
    complex(real64), allocatable :: low(:,:,:)
    real(real64) :: r(nbd,3), t(nbd,3), q(nbd)
    integer(int64) :: j
    integer(int32), parameter :: gradient=nterms*nterms-1
    integer(int32) :: width
    integer :: c, sets

    if (m <= 0) return
    if (m > int(huge(1_int32),int64)/6 .or. nbd > huge(1_int32)) error stop 'quatapprox16: BLAS dimensions'
    ! The SLP value field needs degree 16 of the first set as well.
    sets=merge(2,1,present(chi))
    width=merge(nmodes-1,gradient,present(chi))
    allocate(weights(nbd,3,m,sets),lambda(3,sets,m),low(4,3,sets*m),product(width,3,m))
    if (qa16_line_weights(m,tx,nbd,sxbd,dsxbd,w1,int(sets,int64),1_int64,m,weights,lambda) /= 0) then
      t=transpose(dsxbd)
      do j=1,m
        do c=1,3
          r(:,c)=sxbd(c,:)-tx(c,j)
        end do
        q=w1(:,j)/sqrt(r(:,1)**2+r(:,2)**2+r(:,3)**2)
        lambda(:,1,j)=matmul(dsxbd,q)
        do c=1,3
          weights(:,c,j,1)=q*r(:,c)
        end do
        if (sets == 1) cycle
        weights(:,1,j,2)=q*(r(:,2)*t(:,3)-r(:,3)*t(:,2))
        weights(:,2,j,2)=q*(r(:,3)*t(:,1)-r(:,1)*t(:,3))
        weights(:,3,j,2)=q*(r(:,1)*t(:,2)-r(:,2)*t(:,1))
        lambda(:,2,j)=sum(weights(:,:,j,2),dim=1)
      end do
    end if
    do j=1,m
      low(:,:,sets*(j-1)+1)=linear_moments(lambda(:,1,j),omega(j))
      if (sets == 1) cycle
      low(:,:,2*j)=linear_moments(lambda(:,2,j),0.0_real64)
      low(:,1,2*j)=[omega(j),-lambda(:,1,j)]
    end do
    call dgemm('T','N',width,int(3*m,int32),int(nbd,int32),1.0_real64,basis,int(nbd,int32), &
               weights,int(nbd,int32),0.0_real64,product,width)
    if (sets == 1) then
      if (qa16_dlp_edge_translate(m,tx,product,low,alpha,apply) == 0) return
      block
        complex(real64), allocatable :: ialpha(:,:,:)
        allocate(ialpha(4,ncoeff,m))
        ialpha(:,:3,:)=low
        call edge_moments(m,product,ialpha)
        call qa_omegasdlp_r64(m,tx,ialpha,alpha)
      end block
    else
      allocate(pair(width,3,2,m))
      pair(:,:,1,:)=product
      call dgemm('T','N',gradient,int(3*m,int32),int(nbd,int32),1.0_real64,basis(1,1,2),int(nbd,int32), &
                 weights(1,1,1,2),int(nbd,int32),0.0_real64,product,width)
      pair(:gradient,:,2,:)=product(:gradient,:,:)
      if (qa16_slp_edge_translate(m,tx,pair,low,alpha,chi,apply) /= 0) call slp_moments(m,tx,pair,low,alpha,chi)
    end if
  end subroutine

  ! The same moments for the gradient (order=1) or Hessian (order=2, xx xy xz
  ! yy yz zz) of the DLP at the targets, in blocks of m rows per component. w
  ! holds 1/R and its target derivatives times the line weights
  ! (linepot_lap3ddlp_line_weights_r64), so set s weighs D_s(r/R). For
  ! order=1, scalar_moments are the moments of the DLP itself.
  subroutine qa_lap3ddlp_line_derivative_moments_r64(m, order, tx, nbd, sxbd, dsxbd, basis, w, omega, gradomega, &
                                                       hessomega, moments, scalar_moments, apply)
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
          if (qa16_dlp_edge_translate(nt,tx(:,first:last),product(:,:,0,:),low(:,:3,0,:),rows,apply) /= 0) then
            call edge_moments(nt,product(:,:,0,:),low(:,:,0,:))
            call qa_omegasdlp_r64(nt,tx(:,first:last),low(:,:,0,:),rows)
          end if
          scalar_moments(first:last,:,:)=rows(:,:,:,1)
        end if
      end if
      if (order == 1) then
        call edge_moments(sets*nt,product,low)
        if (qa16_dlpn_backward(nt,tx(:,first:last),low,rows,apply) /= 0) &
          call qa_omegasdlp_r64(nt,tx(:,first:last),low,rows,gradient=.true.)
      else
        ! To be written for a machine without a tuned kernel: the Hessian of the translation.
        if (qa16_dlpnn_backward(nt,tx(:,first:last),product,low,rows) /= 0) &
          error stop 'quatapprox16: the order-16 DLPnn translation has no plain version yet'
      end if
      do c=1,3*order
        moments((c-1)*m+first:(c-1)*m+last,:,:)=rows(:,:,:,c)
      end do
      deallocate(weights,product,rows,low)
    end do
  end subroutine

  ! Scalar DLP matrix rows before contraction with the fitted densities.
  ! A tuned kernel takes the derivative stencil and the backward LocLoc in one pass.
  subroutine qa16_lap3ddlp_edge_translate_r64(m, tx, nbd, sxbd, dsxbd, edge_basis, w1, w3, omega, rows, f0_weights, apply)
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
    allocate(weights(nbd,3,m),low(4,3,m))
    call scalar_edge_weights(m,tx,nbd,sxbd,dsxbd,w1,w3,omega,weights,low,f0_weights)
    call edge_harmonic_product(m,nbd,edge_basis,weights,product)
    if (qa16_dlp_edge_translate(m,tx,product,low,rows,apply) == 0) return
    block
      complex(real64), allocatable :: ialpha(:,:,:)
      allocate(ialpha(4,ncoeff,m))
      ialpha(:,:3,:)=low
      call edge_moments(m,product,ialpha)
      call qa_omegasdlp_r64(m,tx,ialpha,rows)
    end block
  end subroutine

  ! Both sets use degrees 1:15 for the gradient stencil. The chi value
  ! contribution uses the negative of the K3-corrected alpha product through
  ! degree 16, so one product supplies all three contributions.
  subroutine qa16_lap3dslp_edge_translate_r64(m, tx, nbd, sxbd, dsxbd, edge_basis, edge_values, &
                                             w1, w3, omega, alpha, chi, f0_weights, apply)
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
    if (qa16_slp_edge_translate(m,tx,product,low,alpha,chi,apply) /= 0) call slp_moments(m,tx,product,low,alpha,chi)
  end subroutine

  ! DLPn has four moment sets per target. The scratch stays local to
  ! one batch. The three gradient blocks and optional scalar block can
  ! occupy disjoint rows of the same (4*m,136,4) contraction buffer.
  subroutine qa16_lap3ddlpn_edge_translate_r64(m, tx, nbd, sxbd, dsxbd, edge_basis, w1, w3, w5, &
                                              omega, gradomega, moments, f0_weights, ssq_id, ssq_weights, &
                                              ssq_linear, scalar_moments, apply)
    integer(int64), intent(in) :: m, nbd
    real(real64), intent(in) :: tx(3,m), sxbd(3,nbd), dsxbd(3,nbd), edge_basis(nbd,edge_width)
    real(real64), intent(in) :: w1(nbd,m), w3(nbd,m), w5(nbd,m), omega(m), gradomega(3,m)
    real(real64), intent(out) :: moments(:,:,:)                 ! (3*m,136,4)
    real(real64), intent(out), optional :: scalar_moments(:,:,:) ! (m,136,4)
    real(real64), intent(in), optional :: f0_weights(nbd,3,3,m)
    integer(int64), intent(in), optional :: ssq_id(3,m)
    real(real64), intent(in), optional :: ssq_weights(nbd/3,3,0:3,*), ssq_linear(3,3,m)
    logical(c_bool), optional, intent(in) :: apply
    integer(int64), parameter :: dlpn_edge_batch=24
    integer(int64) :: first, last, nt
    integer :: c

    if (m <= 0) return
    if ((present(ssq_id).neqv.present(ssq_weights)).or.(present(ssq_id).neqv.present(ssq_linear))) &
      error stop 'quatapprox16: incomplete DLPn SSQ correction'
    if (present(ssq_id).and.present(f0_weights)) error stop 'quatapprox16: conflicting DLPn corrections'
    do first=1,m,dlpn_edge_batch
      last=min(first+dlpn_edge_batch-1,m)
      nt=last-first+1
      block
        complex(real64), allocatable :: ialpha(:,:,:,:)
        real(real64), allocatable :: local_moments(:,:,:,:)

        allocate(ialpha(4,ncoeff,0:3,nt),local_moments(nt,136,4,3))
        if (present(ssq_id)) then
          call qa_build_tc_chialpha_r64(nt,tx(:,first:last),nbd,sxbd,dsxbd,edge_basis, &
               w1(:,first:last),w3(:,first:last),w5(:,first:last),omega(first:last),gradomega(:,first:last),ialpha, &
               ssq_id=ssq_id(:,first:last),ssq_weights=ssq_weights,ssq_linear=ssq_linear(:,:,first:last))
        else if (present(f0_weights)) then
          call qa_build_tc_chialpha_r64(nt,tx(:,first:last),nbd,sxbd,dsxbd,edge_basis, &
               w1(:,first:last),w3(:,first:last),w5(:,first:last),omega(first:last), &
               gradomega(:,first:last),ialpha,f0_weights(:,:,:,first:last))
        else
          call qa_build_tc_chialpha_r64(nt,tx(:,first:last),nbd,sxbd,dsxbd,edge_basis, &
               w1(:,first:last),w3(:,first:last),w5(:,first:last),omega(first:last), &
               gradomega(:,first:last),ialpha)
        end if

        c=qa16_dlpn_backward(nt,tx(:,first:last),ialpha,local_moments,apply)
        if (c /= 0) call qa_omegasdlp_r64(nt,tx(:,first:last),ialpha,local_moments,gradient=.true.)
        do c=1,3
          moments((c-1)*m+first:(c-1)*m+last,:,:)=local_moments(:,:,:,c)
        end do
        if (present(scalar_moments)) then
          ! T^T I_0 uses the same SSQ-corrected moments as the derivative terms.
          call qa_omegasdlp_r64(nt,tx(:,first:last),ialpha(:,:,0,:),local_moments)
          scalar_moments(first:last,:,:)=local_moments(:,:,:,1)
        end if
      end block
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
    real(real64) :: r(3), tangent(3), b(3), a(3), rinv, rinv3, lambda(3,size(weights,3)/m,m)
    real(real64) :: xx, yy, zz, xy, xz, yz
    integer(int64) :: i, j, sets
    logical :: slp, plain

    ! The fused SLP also has two sets per target, but reuses alpha for the
    ! value term instead of storing a separate array of negative weights.
    slp=size(weights,3,kind=int64)==2*m
    sets=merge(2,1,slp)
    plain=qa16_line_weights(m,tx,nbd,sxbd,dsxbd,w1,sets,sets,1_int64,weights,lambda,w3,f0_weights) /= 0
    if (plain) lambda=0.0_real64
    do j=1,m
      do i=1,merge(nbd,0_int64,plain)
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
        lambda(:,1,j)=lambda(:,1,j)+w1(i,j)*rinv*tangent
        if (slp) then
          a(1)=r(2)*tangent(3)-r(3)*tangent(2)
          a(2)=r(3)*tangent(1)-r(1)*tangent(3)
          a(3)=r(1)*tangent(2)-r(2)*tangent(1)
          weights(i,:,2*j)=w1(i,j)*rinv*a
          lambda(:,2,j)=lambda(:,2,j)+w1(i,j)*rinv*a
        end if
      end do
      ! Transpose grad(g) - value(d), including the K3 correction in the first set.
      if (present(phi_weights)) phi_weights(:,:,j)=-weights(:,:,2*j-1)
      ! The degree-one rows take the field q0*f+qv x f and, for the DLP,
      ! g_asvestas=qv.f of the linear basis f (edge_field), against lambda and
      ! omega: Re(conjg(at).h) with h=(lambda.f, omega*f+f x lambda).
      moments(:,:3,sets*(j-1)+1)=linear_moments(lambda(:,1,j),omega(j))
      if (.not. slp) cycle
      moments(:,:3,2*j)=linear_moments(lambda(:,2,j),0.0_real64)
      ! The DLP has no degree-zero row; the SLP's takes the solid angle and,
      ! against -dy.Re(at_v(1))/R, the 1/R weights.
      moments(:,1,2*j)=[omega(j),-lambda(:,1,j)]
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

  ! The SLP's rows from the products of its two weight sets, set 1 the DLP's. Its value term -b.Re(qv F)/R^3 is minus
  ! the first product, through degree 16.
  subroutine slp_moments(m, tx, product, low, alpha, chi)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(3,m), product(nmodes-1,3,2,m)
    complex(real64), intent(in) :: low(4,3,2,m)
    real(real64), intent(out) :: alpha(m,nsource,4), chi(m,nsource,4)
    integer, parameter :: gradient=nterms*nterms-1
    complex(real64), allocatable :: ialpha(:,:,:), ichi(:,:,:)
    integer :: l, p, row, col

    allocate(ialpha(4,ncoeff,m),ichi(4,ncoeff,m))
    ialpha(:,:3,:)=low(:,:,1,:)
    ichi(:,:3,:)=low(:,:,2,:)
    call edge_moments(m,product(:gradient,:,1,:),ialpha)
    call edge_moments(m,product(:gradient,:,2,:),ichi)
    do l=1,nterms
      row=l*(l+1)/2+l+1
      col=l*l
      ichi(2:,row,:)=ichi(2:,row,:)-product(col,:,1,:)
      do p=1,l
        ichi(2:,row-p,:)=ichi(2:,row-p,:)-cmplx(product(col+2*p-1,:,1,:),product(col+2*p,:,1,:),real64)
      end do
    end do
    call qa_omegasdlp_r64(m,tx,ichi,chi,slp=.true.)
    call qa_omegasdlp_r64(m,tx,ialpha,alpha)
  end subroutine

  ! For targets tx with the 1/R and 1/R^3 line weights w1 and w3 at the edge
  ! nodes and the solid angle omega, ialpha(:,:,j) are the moments of
  ! edge_integrand_packed's integrands of target j's translated coefficients,
  !   sum g1*w1 + sum g3*w3 + g_asvestas*omega
  !     = sum over c and rows of Re(at(c,row,j))*Re(ialpha(c,row,j))+Im(at)*Im(ialpha),
  ! RRQ's Ialpha. Component p of edge_integrand_packed0123 is the integrand of
  ! e_p*at, whose moments through qa_omegasdlp_r64 are those of ialpha times
  ! e_p on the right. With edge_values, ichi are the moments of
  ! qa_lap3dslp_edge_integrand_r64's integrands, RRQ's Ichi.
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
      call dgemm('T','N',value_width,int(3*m,int32),int(nbd,int32),1.0_real64,edge_values,int(nbd,int32), &
                 phi_weights,int(nbd,int32),0.0_real64,phi,value_width)
      do j=1,m
        do c=1,3
          moments(c+1,2:,2*j)=moments(c+1,2:,2*j)+cmplx(phi(:ncoeff-1,c,j),phi(ncoeff:,c,j),real64)
        end do
        ichi(:,:,j)=moments(:,:,2*j)
      end do
    end if
    do j=1,m
      ialpha(:,:,j)=moments(:,:,sets*(j-1)+1)
    end do
  end subroutine

  ! The same for qa_lap3ddlpn_edge_integrand_r64's integrands of the
  ! translation and its target gradient (qa_lap3ddlpn_translate_r64): with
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

  ! ======== Order 4: the Laplace DLP and SLPn by the quaternion fit ========

  ! RRQ's MD at the 10 VR4 nodes in the patch frame: rows c*10+1:(c+1)*10
  ! give component c of the extension Q=sum grad(Im h_k)*a_k.
  subroutine qa4_lap3ddlp_build_matrix_r64(sx, md)
    use qa4_lap3d_mod, only: md_poly, monomial_first, nfit, nmono, nsource, nterms, order4_tables
    real(real64), intent(in) :: sx(3,nsource)
    real(real64), intent(out) :: md(nfit,nfit)
    integer, parameter :: m=nsource
    real(real64) :: t(m,nmono), dh(m,3,nterms*(nterms+1)/2)
    integer :: l, p, k, c, i, alpha

    call order4_tables()
    ! Im(grad R_l^p) at the nodes from md_poly: polynomials of degree l-1,
    ! with the nodes inside so that the sums run across them.
    do i=1,m
      t(i,1)=1.0_real64
      t(i,2)=sx(1,i)
      t(i,3)=sx(2,i)
      t(i,4)=sx(3,i)
      t(i,5)=sx(1,i)*sx(1,i)
      t(i,6)=sx(1,i)*sx(2,i)
      t(i,7)=sx(1,i)*sx(3,i)
      t(i,8)=sx(2,i)*sx(2,i)
      t(i,9)=sx(2,i)*sx(3,i)
      t(i,10)=sx(3,i)*sx(3,i)
      do k=11,16
        t(i,k)=sx(1,i)*t(i,k-6)
      end do
      do k=17,19
        t(i,k)=sx(2,i)*t(i,k-9)
      end do
      t(i,20)=sx(3,i)*t(i,10)
    end do
    ! Only 39 of the 195 coefficients are nonzero; a zero term adds nothing.
    do l=1,nterms
      do p=1,l
        k=l*(l-1)/2+p
        do c=1,3
          dh(:,c,k)=0.0_real64
          do alpha=monomial_first(l-1),monomial_first(l)-1
            if (md_poly(alpha,c,k)==0.0_real64) cycle
            dh(:,c,k)=dh(:,c,k)+md_poly(alpha,c,k)*t(:,alpha)
          end do
        end do
      end do
    end do
    ! Every block but the four diagonal ones is set below.
    do k=0,3
      md(k*m+1:(k+1)*m,k*nsource+1:(k+1)*nsource)=0.0_real64
    end do
    do k=1,nterms*(nterms+1)/2
      ! The DLP fit uses the quaternion gradient blocks with a zero diagonal.
      do i=1,m
        md(i,nsource+k)=-dh(i,1,k)
        md(i,2*nsource+k)=-dh(i,2,k)
        md(i,3*nsource+k)=-dh(i,3,k)
        md(m+i,k)=dh(i,1,k)
        md(m+i,2*nsource+k)=-dh(i,3,k)
        md(m+i,3*nsource+k)=dh(i,2,k)
        md(2*m+i,k)=dh(i,2,k)
        md(2*m+i,nsource+k)=dh(i,3,k)
        md(2*m+i,3*nsource+k)=-dh(i,1,k)
        md(3*m+i,k)=dh(i,3,k)
        md(3*m+i,nsource+k)=-dh(i,2,k)
        md(3*m+i,2*nsource+k)=dh(i,1,k)
      end do
    end do
  end subroutine

  ! The scalar density sigma at the VR4 nodes. lu and pivots, when given, are
  ! the factor of md^H, for Q=X*i+Y*j+Z*k; without them the call factors.
  ! One solve without refinement: the order-4 work needs about 1e-6, and a
  ! refinement step changes the potential far below that.
  subroutine qa4_lap3ddlp_fit_r64(md, sigma, a, lu, pivots)
    use qa4_lap3d_mod, only: nfit, nsource
    real(real64), intent(in) :: md(nfit,nfit), sigma(nsource)
    real(real64), intent(out) :: a(4,nsource)
    real(real64), intent(in), optional :: lu(nsource,nsource,4)
    integer, intent(in), optional :: pivots(nsource)
    real(real64) :: factor(nsource,nsource,4), rhs(nsource,4)
    integer :: factor_pivots(nsource), info, i, j

    ! A supplied factorization is used in place, without a copy.
    if (.not.(present(lu) .and. present(pivots))) then
      factor(:,:,1)=0.0_real64
      do j=1,nsource
        do i=1,nsource
          factor(i,j,2)=-md(nsource+j,i)
          factor(i,j,3)=-md(2*nsource+j,i)
          factor(i,j,4)=-md(3*nsource+j,i)
        end do
      end do
      call quaternion_factor(nsource,factor,factor_pivots,info)
      if (info /= 0) error stop 'quatapprox16: order-4 DLP factorization failed'
    end if
    rhs=0.0_real64
    rhs(:,1)=sigma
    if (present(lu) .and. present(pivots)) then
      call quaternion_solve_adjoint(nsource,lu,pivots,rhs)
    else
      call quaternion_solve_adjoint(nsource,factor,factor_pivots,rhs)
    end if
    do j=1,4
      do i=1,nsource
        a(j,i)=rhs(i,j)
      end do
    end do
  end subroutine

  ! qa4_lap3ddlp_build_matrix_r64 and qa4_lap3ddlp_fit_r64 in one call for
  ! the nodes sx in the patch frame. A tuned kernel builds the factor's
  ! rows from md_poly without md. It declines a zero or nonfinite pivot,
  ! which leaves the two calls.
  subroutine qa4_lap3ddlp_build_fit_r64(sx, sigma, a)
    use qa4_lap3d_mod, only: md_poly, nfit, nsource, order4_tables
    real(real64), intent(in) :: sx(3,nsource), sigma(nsource)
    real(real64), intent(out) :: a(4,nsource)
    real(real64) :: md(nfit,nfit)

    call order4_tables()
    if (qa4_lap3ddlp_build_fit(sx,md_poly,sigma,a) == 0) return
    call qa4_lap3ddlp_build_matrix_r64(sx,md)
    call qa4_lap3ddlp_fit_r64(md,sigma,a)
  end subroutine

  ! The coefficients map(:,:,j) of qa4_lap3ddlp_build_fit_r64 for the unit
  ! density at each node j.
  subroutine qa_lap3ddlp_build_fit_map_r64(sx, map)
    use qa4_lap3d_mod, only: md_poly, nfit, nsource, order4_tables
    real(real64), intent(in) :: sx(3,nsource)
    real(real64), intent(out) :: map(4,nsource,nsource)
    real(real64) :: md(nfit,nfit), lu(nsource,nsource,4), rhs(nsource,nsource,4)
    integer :: pivots(nsource), info, i

    call order4_tables()
    if (qa4_lap3ddlp_build_fit_map(sx,md_poly,map) == 0) return
    call qa4_lap3ddlp_build_matrix_r64(sx,md)
    lu(:,:,1)=0
    do i=1,3
      lu(:,:,i+1)=md(i*nsource+1:(i+1)*nsource,:nsource)
    end do
    call quaternion_factor(nsource,lu,pivots,info)
    if (info /= 0) error stop 'quatapprox16: order-4 DLP factorization failed'
    rhs=0
    do i=1,nsource
      rhs(i,i,1)=1
    end do
    call quaternion_solve(nsource,nsource,lu,pivots,rhs)
    do i=1,4
      map(i,:,:)=transpose(rhs(:,:,i))
    end do
  end subroutine

  ! The DLP's edge sum for the fits a, before its -1/(4*pi):
  ! tau.(L-F)/R+(r.F)(r.tau)/R^3 with r=s-t, tau=ds/du, F the field of a and
  ! L its linear part, plus the linear term times the solid angle.
  ! d(1/R)/du=-r.tau/R^3 on the closed boundary leaves (tau.L+r.F')/R, the
  ! numerator a cubic in u through its values at the GL4 nodes, so SSQ needs
  ! the weights w1 of 1/R and no remainder. omega is the solid angle of the
  ! gauge direction, 2*pi more for self targets. The boundary must be closed:
  ! the three edges in turn, each starting where the one before ends.
  ! moments, int t^k/R dt for k=0:3 with the edge at t in (-1,1), takes the
  ! place of w1, which is then not used.
  subroutine qa_lap3ddlp_edge_integration_r64(m, tx, sxbd, dsxbd, nc, a, tgl, w1, omega, pot, moments)
    use qa4_lap3d_mod, only: adjoint_first, adjoint_term, adjoint_value, edge_weights, harmonic_index, &
         harmonic_value, nedge, nsource, order4_tables, quaternion_rows
    integer(int64), intent(in) :: m
    integer, intent(in) :: nc
    real(real64), intent(in) :: tx(3,m), sxbd(3,12), dsxbd(3,12), a(4,nsource,nc), tgl(nedge), w1(nedge,3,m), omega(m)
    real(real64), intent(out) :: pot(nc,m)
    real(real64), intent(in), optional :: moments(4,3,m)
    integer(int64) :: j
    integer :: n

    if (m <= 0) return
    call order4_tables()
    if (qa4_dlp_edge_integration(m,tx,sxbd,dsxbd,nc,a,harmonic_index,harmonic_value,adjoint_first, &
         adjoint_term,adjoint_value,tgl,w1,omega,moments,pot) == 0) return
    ! In a block: arrays sized by m or nc come from the heap at its entry.
    block
      real(real64) :: v1(12,m), rows(m,nsource,4)

      call edge_weights(m,tx,sxbd,tgl,w1,v1,moments=moments)
      call quaternion_rows(m,tx,sxbd,dsxbd,v1,omega,rows)
      do j=1,m
        do n=1,nc
          pot(n,j)=sum(rows(j,:,:)*transpose(a(:,:,n)))
        end do
      end do
    end block
  end subroutine

  ! The quaternion fit of qa4_lap3ddlp_fit_r64 for nc vector densities f(3,10,nc).
  subroutine qa_lap3dslpn_build_fit_r64(sx, nc, f, a)
    use qa4_lap3d_mod, only: md_poly, nfit, nsource, order4_tables, solve
    real(real64), intent(in) :: sx(3,nsource)
    integer, intent(in) :: nc
    real(real64), intent(in) :: f(3,nsource,nc)
    real(real64), intent(out) :: a(4,nsource,nc)
    real(real64) :: md(nfit,nfit), rhs(nfit,nc)
    integer :: c, k

    call order4_tables()
    if (qa4_lap3dslpn_build_fit(sx,md_poly,nc,f,a) == 0) return
    call qa4_lap3ddlp_build_matrix_r64(sx,md)
    rhs=0
    do k=1,nc
      do c=1,3
        rhs(c*nsource+1:(c+1)*nsource,k)=f(c,:,k)
      end do
    end do
    call solve(nfit,nc,md,rhs)
    do k=1,nc
      a(:,:,k)=transpose(reshape(rhs(:,k),[nsource,4]))
    end do
  end subroutine

  ! The vector part of the DLP edge sum for a fitted to the vector density
  ! f: -4 pi times the gradient of the SLP for f=-n sigma. The DLP's row of
  ! a(:,k) is a quaternion q with pot=Re(q a), so the vector part is Im(q a).
  ! As the DLP's, by parts over 1/R alone, from the SSQ weights w1 and the
  ! solid angle omega of the gauge direction, 2*pi more for self targets, or
  ! from the moments in place of w1.
  subroutine qa_lap3dslpn_edge_integration_r64(m, tx, sxbd, dsxbd, nc, a, tgl, w1, omega, grad, moments)
    use qa4_lap3d_mod, only: adjoint_first, adjoint_term, adjoint_value, component_sign, cross, edge_weights, &
         harmonic_index, harmonic_value, nedge, nsource, order4_tables, quaternion_rows
    integer(int64), intent(in) :: m
    integer, intent(in) :: nc
    real(real64), intent(in) :: tx(3,m), sxbd(3,12), dsxbd(3,12), a(4,nsource,nc), tgl(nedge), w1(nedge,3,m), omega(m)
    real(real64), intent(out) :: grad(3,nc,m)
    real(real64), intent(in), optional :: moments(4,3,m)
    integer(int64) :: j
    integer :: k, n

    if (m <= 0) return
    call order4_tables()
    if (qa4_slpn_edge_integration(m,tx,sxbd,dsxbd,nc,a,harmonic_index,harmonic_value,adjoint_first, &
         adjoint_term,adjoint_value,tgl,w1,omega,moments,grad) == 0) return
    block
      real(real64) :: v1(12,m), rows(m,nsource,4), q(4)

      call edge_weights(m,tx,sxbd,tgl,w1,v1,moments=moments)
      call quaternion_rows(m,tx,sxbd,dsxbd,v1,omega,rows)
      grad=0
      do j=1,m
        do k=1,nsource
          q=component_sign*rows(j,k,:)
          do n=1,nc
            grad(:,n,j)=grad(:,n,j)+q(1)*a(2:,k,n)+a(1,k,n)*q(2:)+cross(q(2:),a(2:,k,n))
          end do
        end do
      end do
    end block
  end subroutine

  ! ======== Order 4: the Laplace SLP, DLPn and DLPnn by one harmonic fit ========

  ! phi is harmonic of degree 4. On the patch int phi d(1/R)/dn - (dphi/dn)/R
  ! is J[phi](t) = -omega phi(t) - oint (r x tau).P/R du, r=y-t, tau=dy/du,
  ! P=int_0^1 grad phi(t+s r) ds. phi=density, dphi/dn=0 gives 4 pi DLP and
  ! phi=0, dphi/dn=-density gives 4 pi SLP. All data are in one frame whose z
  ! axis is near the mean normal, edges counterclockwise about it.

  ! Coefficients c(25,nc) of phi from rhs(25,nc): phi at the nodes sx, then
  ! dphi/dn there with the normals snx, then phi at sxbd(:,qa_lap3d_fit_nodes).
  subroutine qa_lap3d_build_fit_r64(sx, snx, sxbd, nc, rhs, c)
    use qa4_lap3d_mod, only: harmonic_basis, harmonic_slopes, nbasis, nsource, solve
    real(real64), intent(in) :: sx(3,nsource), snx(3,nsource), sxbd(3,12)
    integer, intent(in) :: nc
    real(real64), intent(in) :: rhs(nbasis,nc)
    real(real64), intent(out) :: c(nbasis,nc)
    real(real64) :: A(nbasis,nbasis), h(nbasis)
    integer :: i

    if (qa4_lap3d_build_fit(sx,snx,sxbd,nc,rhs,c) == 0) return
    do i=1,nsource
      call harmonic_basis(sx(:,i),h)
      A(i,:)=h
      call harmonic_slopes(h,snx(:,i),A(nsource+i,:))
    end do
    do i=1,5
      call harmonic_basis(sxbd(:,qa_lap3d_fit_nodes(i)),h)
      A(2*nsource+i,:)=h
    end do
    c=rhs
    call solve(nbasis,nc,A,c)
  end subroutine

  ! 4 pi times the SLP of the nc densities behind c at the targets tx: J,
  ! from the SSQ weights w1 of 1/R at the edge nodes and the solid angle
  ! omega of the frame's z axis, 2*pi more for self targets, or from the
  ! moments in place of w1, whose first extent may be larger than 4.
  subroutine qa_lap3dslp_edge_integration_r64(m, tx, sxbd, dsxbd, nc, c, tgl, w1, omega, pot, moments)
    use qa4_lap3d_mod, only: edge_weights, harmonic_rows, nbasis, nedge
    integer(int64), intent(in) :: m
    integer, intent(in) :: nc
    real(real64), intent(in) :: tx(3,m), sxbd(3,12), dsxbd(3,12), c(nbasis,nc), tgl(nedge), w1(nedge,3,m), omega(m)
    real(real64), intent(in), optional, contiguous :: moments(:,:,:)
    real(real64), intent(out) :: pot(nc,m)
    integer(int64) :: j, nm

    if (m <= 0) return
    nm=4
    if (present(moments)) nm=size(moments,1)
    if (qa4_slp_edge_integration(m,tx,sxbd,dsxbd,nc,c,tgl,w1,omega,nm,moments,pot) == 0) return
    block
      real(real64) :: v1(12,m), row(nbasis)

      call edge_weights(m,tx,sxbd,tgl,w1,v1,moments=moments)
      do j=1,m
        call harmonic_rows(tx(:,j),sxbd,dsxbd,v1(:,j),omega(j),row)
        pot(:,j)=matmul(row,c)
      end do
    end block
  end subroutine

  ! 4 pi times the gradient of the DLP: grad J, by components, densities and
  ! targets. The weights w1, the roots and the K3 remainder's moments are
  ! those of qa_lap3ddlp_edge_integration_r64. For c of the SLP leave out
  ! rfc, troot and correction: phi is 0 on the patch, and dropping the edge
  ! integral of the fit's phi over R^3, noise that grows as 1/distance to an
  ! edge, gives the SLP's gradient from the weights w1 alone, or from the
  ! moments(4,3,m) in place of w1. The DLP's gradient takes moments(10,3,m)
  ! with int t^k/R^3 dt, k=0:5, for the pairs with rfc < 4, and then troot,
  ! correction and w1 hold those with rfc = 4 alone, one after the other, as
  ! linepot_build_ssq_weights_r64 leaves them with nq.
  subroutine qa_lap3ddlpn_edge_integration_r64(m, tx, sxbd, dsxbd, nc, c, tgl, rfc, troot, correction, &
                                                w1, omega, grad, moments)
    use qa4_lap3d_mod, only: cross, edge_weights, harmonic_basis, harmonic_gradient, harmonic_rows, nbasis, &
         nedge
    integer(int64), intent(in) :: m
    integer, intent(in) :: nc
    real(real64), intent(in) :: tx(3,m), sxbd(3,12), dsxbd(3,12), c(nbasis,nc)
    real(real64), intent(in) :: tgl(nedge), w1(nedge,3,m), omega(m)
    integer(int64), intent(in), optional :: rfc(3,m)
    complex(real64), intent(in), optional :: troot(3,m), correction(1,3,m)
    real(real64), intent(in), optional, contiguous :: moments(:,:,:)
    real(real64), intent(out) :: grad(3,nc,m)
    integer(int64) :: j
    integer :: i, k, a

    if (m <= 0) return
    if (qa4_dlpn_edge_integration(m,tx,sxbd,dsxbd,nc,c,tgl,rfc,troot,correction,w1,omega,moments,grad) == 0) return
    block
      real(real64) :: v1(12,m), v3(3,12,m), row(nbasis)
      real(real64) :: dc(nbasis,nc,3), phi(nc,12), dphi(3,nc,12), h(nbasis)

      if (present(correction)) then
        call edge_weights(m,tx,sxbd,tgl,w1,v1,rfc,troot,correction,v3,moments=moments)
      else
        call edge_weights(m,tx,sxbd,tgl,w1,v1,moments=moments)
        v3=0
      end if
      call harmonic_gradient(nc,c,dc)
      ! phi and tau x grad phi at the edge nodes
      do i=1,12
        call harmonic_basis(sxbd(:,i),h)
        phi(:,i)=matmul(h,c)
        do a=1,3
          dphi(a,:,i)=matmul(h,dc(:,:,a))
        end do
        do k=1,nc
          dphi(:,k,i)=cross(dsxbd(:,i),dphi(:,k,i))
        end do
      end do
      do j=1,m
        call harmonic_rows(tx(:,j),sxbd,dsxbd,v1(:,j),omega(j),row)
        do a=1,3
          grad(a,:,j)=matmul(row,dc(:,:,a))
        end do
        do i=1,12
          do k=1,nc
            grad(:,k,j)=grad(:,k,j)+v1(i,j)*dphi(:,k,i)-v3(:,i,j)*phi(k,i)
          end do
        end do
      end do
    end block
  end subroutine

  ! 4 pi times the Hessian xx, xy, xz, yy, yz, zz of the DLP: component j of
  ! the gradient of J[d phi/dx_a], and the derivative in t_j of the edge terms
  ! of component a, averaged with a and j exchanged. The average drops the
  ! antisymmetric term phi (tau x e_j)_a/R^3 and is more accurate.
  ! moments(16,3,m) go on with int t^k/R^5 dt, k=0:5.
  subroutine qa_lap3ddlpnn_edge_integration_r64(m, tx, sxbd, dsxbd, nc, c, tgl, rfc, troot, correction, &
                                                 w1, omega, hess, moments)
    use qa4_lap3d_mod, only: cross, edge_weights, harmonic_basis, harmonic_gradient, harmonic_rows, nbasis, &
         nedge
    integer(int64), intent(in) :: m, rfc(3,m)
    integer, intent(in) :: nc
    real(real64), intent(in) :: tx(3,m), sxbd(3,12), dsxbd(3,12), c(nbasis,nc)
    real(real64), intent(in) :: tgl(nedge), w1(nedge,3,m), omega(m)
    complex(real64), intent(in) :: troot(3,m), correction(2,3,m)
    real(real64), intent(in), optional, contiguous :: moments(:,:,:)
    real(real64), intent(out) :: hess(6,nc,m)
    integer, parameter :: first(5)=[1,1,1,2,2], second(5)=[1,2,3,2,3]
    integer(int64) :: l
    integer :: i, j, k, a, q

    if (m <= 0) return
    if (qa4_dlpnn_edge_integration(m,tx,sxbd,dsxbd,nc,c,tgl,rfc,troot,correction,w1,omega,moments,hess) == 0) return
    block
      real(real64) :: v1(12,m), v3(3,12,m), vr(3,12,m), v5(5,12,m), row(nbasis)
      real(real64) :: dc(nbasis,nc,3), ddc(nbasis,nc,3,3), phi(nc,12), dphi(3,nc,12), tphi(3,nc,12), ddphi(3,3,nc,12)
      real(real64) :: h(nbasis)

      call edge_weights(m,tx,sxbd,tgl,w1,v1,rfc,troot,correction,v3,vr,v5,moments)
      call harmonic_gradient(nc,c,dc)
      do a=1,3
        call harmonic_gradient(nc,dc(:,:,a),ddc(:,:,:,a))
      end do
      do i=1,12
        call harmonic_basis(sxbd(:,i),h)
        phi(:,i)=matmul(h,c)
        do a=1,3
          dphi(a,:,i)=matmul(h,dc(:,:,a))
          do j=1,3
            ddphi(j,a,:,i)=matmul(h,ddc(:,:,j,a))
          end do
        end do
        do k=1,nc
          tphi(:,k,i)=cross(dsxbd(:,i),dphi(:,k,i))
          do a=1,3
            ddphi(:,a,k,i)=cross(dsxbd(:,i),ddphi(:,a,k,i))
          end do
        end do
      end do
      do l=1,m
        call harmonic_rows(tx(:,l),sxbd,dsxbd,v1(:,l),omega(l),row)
        do q=1,5
          a=first(q)
          j=second(q)
          hess(q,:,l)=matmul(row,ddc(:,:,a,j))
          do i=1,12
            hess(q,:,l)=hess(q,:,l)+0.5_real64*(v1(i,l)*(ddphi(j,a,:,i)+ddphi(a,j,:,i))-v3(j,i,l)*dphi(a,:,i) &
                 -v3(a,i,l)*dphi(j,:,i)+vr(j,i,l)*tphi(a,:,i)+vr(a,i,l)*tphi(j,:,i))-v5(q,i,l)*phi(:,i)
          end do
        end do
        hess(6,:,l)=-(hess(1,:,l)+hess(4,:,l))
      end do
    end block
  end subroutine

  ! ======== Order 4: Stokes ========

  ! Order-4 Stokes SLP, SLPn, DLP and DLPn of one patch at its near and self
  ! targets, viscosity 1, from harmonic fits of degree 4 (qa_lap3d_build_fit_r64)
  ! and the SSQ edge weights above.
  !
  ! With r=y-t, tau=dy/du on the edges, c=r x tau and J above, write
  !   G[phi] = J[grad phi] + oint tau x grad phi/R du.
  ! G is the gradient of J without its phi c/R^3 on the edges, so 4 pi times
  ! the gradient of the SLP for phi=0, dphi/dn=-density on the patch. Below
  ! phi(value;slope) has these data on the patch, F_ij=d_i f_j is the surface
  ! gradient of the density f, div its trace, n the normal, kappa=div n,
  ! s=n.f and x the target.
  !   8 pi SLP_i = J[phi_i] + G_i[phi_4] - x_j G_i[phi_j],
  !     phi_j(0;-f_j), phi_4(0;-y.f).
  !   4 pi DLP_i = J[chi_i] + G_i[psi] - x_j G_i[phi_j] + oint (f x tau)_i/R
  !       - c_i r.f/R^3 du,
  !     phi_j(f_j;0), psi(y.f;s), chi_i(0;-g_i), g_i=F_ij n_j-n_i div f.
  !   4 pi SLPn_i = a.x G_i[w] - a_m (G_i[phi_m] + G_m[theta_i])
  !       - oint a.r (p r - s c)_i/R^3 du,
  !     w(s;div f-kappa s), phi_m(y_m s;y_m (div f-kappa s)+f_m-n_m s),
  !     theta_i(0;f_i), a the target's normal and p=tau.(n x f).
  !   4 pi DLPn_i = 2 a.x G_i[w] - a_m (G_i[phi_m] + G_m[theta_i])
  !       + oint ((a.r) q + (a.q) r - (a.c) f - (a.f) c - 2 a.r (p r - s c))/R^3
  !       - 6 a.r r.q r/R^5 du, q=tau x f,
  !     as the SLPn's with g for f in w, s and p, and
  !     phi_m(2 y_m s-f_m;2 y_m (div g-kappa s)+g_m-2 n_m s), theta_i(-f_i;g_i).
  ! The principal values on the surface. Every kernel is then a sum over the
  ! four weights 1, x or a.x, a of twelve functions, whose integrals of the
  ! harmonic basis need one pass per target.

  ! The fits of the densities f(3,10,nc) take the data of one patch in the
  ! frame of qa_lap3d_build_fit_r64: nodes sx, unit normals snx, tangents rts
  ! and rps, edge nodes sxbd and dsxbd; du and dv differentiate nodal values,
  ! edge_p interpolates them to the edge nodes. The result is c(i,m,:,k), the
  ! functions of component i with weight m, their terms e(i,m,:,k) over R at
  ! the edge nodes and the edge values v: f of the DLP, p and s of the SLPn,
  ! f, p and s of the DLPn.
  subroutine qa4_sto3d_build_fit_r64(ikernel, sx, snx, rts, rps, sxbd, dsxbd, du, dv, edge_p, nc, f, c, e, v)
    use qa4_sto3d_mod, only: fit_gradients, nb, nbasis, nsource, QA4_STO3DDLP, QA4_STO3DSLP, QA4_STO3DSLPN, &
         stokes_g, surface_gradient, traction_data
    use qa4_lap3d_mod, only: cross
    integer, intent(in) :: ikernel, nc
    real(real64), intent(in) :: sx(3,nsource), snx(3,nsource), rts(3,nsource), rps(3,nsource), sxbd(3,nb), dsxbd(3,nb)
    real(real64), intent(in) :: du(nsource,nsource), dv(nsource,nsource), edge_p(nb,nsource), f(3,nsource,nc)
    real(real64), intent(out) :: c(3,0:3,nbasis,nc), e(3,0:3,nb,nc), v(5,nb,nc)
    real(real64) :: rhs(nbasis,7), phi(nbasis,7), g(nbasis,7,3), edge(3,nb,7), grad(3,3,nsource), h(3,nsource), s
    integer :: k, i, j, nf

    if (qa4_sto3d_build_fit(ikernel,sx,snx,rts,rps,sxbd,dsxbd,du,dv,edge_p,nc,f,c,e,v) == 0) return
    do k=1,nc
      v(:,:,k)=0
      rhs=0
      nf=7
      if (ikernel /= QA4_STO3DSLP) then
        call surface_gradient(snx,rts,rps,du,dv,f(:,:,k),grad)
        do i=1,nsource
          h(:,i)=stokes_g(snx(:,i),grad(:,:,i))
        end do
      end if
      select case (ikernel)
      case (QA4_STO3DSLP)
        nf=4
        do j=1,3
          rhs(nsource+1:2*nsource,j)=-f(j,:,k)
        end do
        rhs(nsource+1:2*nsource,4)=-sum(sx*f(:,:,k),1)
      case (QA4_STO3DDLP)
        v(:3,:,k)=matmul(f(:,:,k),transpose(edge_p))
        do i=1,nsource
          s=sum(snx(:,i)*f(:,i,k))
          rhs(i,:3)=f(:,i,k)
          rhs(i,4)=sum(sx(:,i)*f(:,i,k))
          rhs(nsource+i,4)=s
          rhs(nsource+i,5:7)=-h(:,i)
        end do
        do i=1,5
          j=qa_lap3d_fit_nodes(i)
          rhs(2*nsource+i,:3)=v(:3,j,k)
          rhs(2*nsource+i,4)=sum(sxbd(:,j)*v(:3,j,k))
        end do
      case (QA4_STO3DSLPN)
        call traction_data(1._real64,sx,snx,rts,rps,sxbd,dsxbd,du,dv,edge_p,f(:,:,k),rhs,v(1:2,:,k))
      case default
        call traction_data(2._real64,sx,snx,rts,rps,sxbd,dsxbd,du,dv,edge_p,h,rhs,v(4:5,:,k),f(:,:,k))
        v(:3,:,k)=matmul(f(:,:,k),transpose(edge_p))
      end select
      call qa_lap3d_build_fit_r64(sx,snx,sxbd,nf,rhs,phi)
      call fit_gradients(nf,sxbd,dsxbd,phi,g(:,:nf,:),edge)
      if (ikernel == QA4_STO3DSLP .or. ikernel == QA4_STO3DDLP) then
        do i=1,3
          c(i,0,:,k)=phi(:,merge(i,4+i,nf==4))+g(:,4,i)
          e(i,0,:,k)=edge(i,:,4)
          do j=1,3
            c(i,j,:,k)=-g(:,j,i)
            e(i,j,:,k)=-edge(i,:,j)
          end do
        end do
        if (ikernel == QA4_STO3DSLP) cycle
        do i=1,nb
          e(:,0,i,k)=e(:,0,i,k)+cross(v(:3,i,k),dsxbd(:,i))
        end do
      else
        do i=1,3
          c(i,0,:,k)=g(:,1,i)
          e(i,0,:,k)=edge(i,:,1)
          do j=1,3
            c(i,j,:,k)=-g(:,1+j,i)-g(:,4+i,j)
            e(i,j,:,k)=-edge(i,:,1+j)-edge(j,:,4+i)
          end do
        end do
      end if
    end do
  end subroutine

  ! 8 pi times the SLP or 4 pi times the DLP, SLPn and DLPn u(3,nc,m) at the
  ! targets tx, the tractions along the targets' normals tnx, from linepot16's
  ! weights w1, the roots and remainders of qa_lap3ddlpn_edge_integration_r64
  ! and the solid angle omega as in qa_lap3dslp_edge_integration_r64. The SLP
  ! takes w1 alone, or the moments of qa_lap3dslp_edge_integration_r64 in its
  ! place, and a depth of 2 is the DLPn's. moments with a depth of 1 are those
  ! of qa_lap3ddlpn_edge_integration_r64. The DLPn's go on with int t^k/R^3 dt
  ! and int t^k/R^5 dt, k=0:7, as its terms over R^5 are of higher degree.
  subroutine qa_sto3d_edge_integration_r64(ikernel, m, tx, tnx, sxbd, dsxbd, nc, c, e, v, tgl, rfc, troot, depth, &
                                            correction, w1, omega, u, moments)
    use qa4_sto3d_mod, only: edge_sums, nb, nbasis, nedge, npanel_dlpn, QA4_STO3DDLP, QA4_STO3DDLPN, &
         QA4_STO3DSLP, QA4_STO3DSLPN
    use qa4_lap3d_mod, only: edge_weights, harmonic_rows, npanel
    integer, intent(in) :: ikernel, nc, depth
    integer(int64), intent(in) :: m, rfc(3,m)
    real(real64), intent(in) :: tx(3,m), tnx(3,m), sxbd(3,nb), dsxbd(3,nb), c(3,0:3,nbasis,nc), e(3,0:3,nb,nc), v(5,nb,nc)
    real(real64), intent(in) :: tgl(nedge), w1(nedge,3,m), omega(m)
    complex(real64), intent(in) :: troot(3,m), correction(depth,3,m)
    real(real64), intent(in), optional :: moments(4+merge(npanel_dlpn,npanel,depth==2)*depth,3,m)
    real(real64), intent(out) :: u(3,nc,m)
    integer(int64) :: j
    integer :: k, q

    if (m <= 0) return
    if (qa4_sto3d_edge_integration(ikernel,m,tx,tnx,sxbd,dsxbd,nc,c,e,v,tgl,rfc,troot,correction, &
         w1,omega,moments,u) == 0) return
    block
      real(real64) :: v1(nb,m), row(nbasis), b(0:3)

      call edge_weights(m,tx,sxbd,tgl,w1,v1,moments=moments)
      do j=1,m
        if (ikernel == QA4_STO3DSLP .or. ikernel == QA4_STO3DDLP) then
          b=[1._real64,tx(:,j)]
        else
          b=[merge(2,1,ikernel==QA4_STO3DDLPN)*sum(tnx(:,j)*tx(:,j)),tnx(:,j)]
        end if
        call harmonic_rows(tx(:,j),sxbd,dsxbd,v1(:,j),omega(j),row)
        do k=1,nc
          u(:,k,j)=0
          do q=0,3
            u(:,k,j)=u(:,k,j)+b(q)*(matmul(c(:,q,:,k),row)+matmul(e(:,q,:,k),v1(:,j)))
          end do
        end do
      end do
      select case (ikernel)
      case (QA4_STO3DDLP)
        call edge_sums(1,m,tx,sxbd,nc,v,tgl,rfc,troot,depth,correction,w1,u,moments=moments)
      case (QA4_STO3DSLPN)
        call edge_sums(2,m,tx,sxbd,nc,v,tgl,rfc,troot,depth,correction,w1,u,tnx,moments)
      case (QA4_STO3DDLPN)
        call edge_sums(3,m,tx,sxbd,nc,v,tgl,rfc,troot,depth,correction,w1,u,tnx,moments)
      end select
    end block
  end subroutine

  ! The same multiples of the 3 x 3 blocks u(:,s,:), by columns, whose entry (i,j) is
  ! component i for the density e_j at node s alone, the fits included.
  subroutine qa4_sto3d_edge_translate_r64(ikernel, m, tx, tnx, sx, snx, rts, rps, sxbd, dsxbd, du, dv, edge_p, tgl, rfc, &
                                          troot, depth, correction, w1, omega, u, moments)
    use qa4_sto3d_mod, only: nb, nbasis, nedge, npanel_dlpn, nsource
    use qa4_lap3d_mod, only: npanel
    integer, intent(in) :: ikernel, depth
    integer(int64), intent(in) :: m, rfc(3,m)
    real(real64), intent(in) :: tx(3,m), tnx(3,m), sx(3,nsource), snx(3,nsource), rts(3,nsource), rps(3,nsource)
    real(real64), intent(in) :: sxbd(3,nb), dsxbd(3,nb), du(nsource,nsource), dv(nsource,nsource), edge_p(nb,nsource)
    real(real64), intent(in) :: tgl(nedge), w1(nedge,3,m), omega(m)
    complex(real64), intent(in) :: troot(3,m), correction(depth,3,m)
    real(real64), intent(in), optional :: moments(4+merge(npanel_dlpn,npanel,depth==2)*depth,3,m)
    real(real64), intent(out) :: u(9,nsource,m)
    real(real64), allocatable :: f(:,:,:), c(:,:,:,:), e(:,:,:,:), v(:,:,:)
    integer :: i, j

    if (m <= 0) return
    if (qa4_sto3d_edge_translate(ikernel,m,tx,tnx,sx,snx,rts,rps,sxbd,dsxbd,du,dv,edge_p,tgl,rfc,troot, &
         correction,w1,omega,moments,u) == 0) return
    allocate(f(3,nsource,3*nsource),c(3,0:3,nbasis,3*nsource),e(3,0:3,nb,3*nsource),v(5,nb,3*nsource))
    f=0
    do i=1,nsource
      do j=1,3
        f(j,i,3*(i-1)+j)=1
      end do
    end do
    call qa4_sto3d_build_fit_r64(ikernel,sx,snx,rts,rps,sxbd,dsxbd,du,dv,edge_p,3*nsource,f,c,e,v)
    call qa_sto3d_edge_integration_r64(ikernel,m,tx,tnx,sxbd,dsxbd,3*nsource,c,e,v,tgl,rfc,troot,depth,correction, &
         w1,omega,u,moments)
  end subroutine

  ! ======== Quaternion linear algebra ========

  subroutine quaternion_factor(n,lu,pivots,info,block_size)
    integer, intent(in) :: n
    real(real64), intent(inout) :: lu(n,n,4)
    integer, intent(out) :: pivots(n), info
    integer, intent(in), optional :: block_size
    real(real64) :: scores(n), scale, inv_pivot(4), scaled_pivot(4), pivot_scale, upper(4), swap
    integer :: k, pivot, i, j, component, first, last, width, trailing, step, left, right, h

    info=qa16_quaternion_factor(n,lu,pivots,block_size)
    if (info >= 0) return
    info=0
    step=default_block_size
    if (present(block_size)) step=max(1,block_size)
    do first=1,n,step
      last=min(first+step-1,n)
      width=last-first+1
      do k=first,last
        ! One common scale preserves ordering while avoiding overflow in squared moduli.
        scale=maxval(abs(lu(k:n,k,:)))
        if (scale == 0.0_real64) then
          info=k
          return
        end if
        scores(k:n)=sum((lu(k:n,k,:)/scale)**2,dim=2)
        pivot=k-1+maxloc(scores(k:n),dim=1)
        pivots(k)=pivot
        do component=1,4
          do j=1,n
            swap=lu(k,j,component)
            lu(k,j,component)=lu(pivot,j,component)
            lu(pivot,j,component)=swap
          end do
        end do
        pivot_scale=maxval(abs(lu(k,k,:)))
        scaled_pivot=lu(k,k,:)/pivot_scale
        inv_pivot=conjugate(scaled_pivot)/sum(scaled_pivot*scaled_pivot)
        do i=k+1,n
          ! Right division is required to eliminate entries below a quaternion pivot.
          lu(i,k,:)=multiply(lu(i,k,:)/pivot_scale,inv_pivot)
        end do
        do j=k+1,last
          upper=lu(k,j,:)
          do i=k+1,n
            lu(i,j,1)=lu(i,j,1)-(lu(i,k,1)*upper(1)-lu(i,k,2)*upper(2) &
                     -lu(i,k,3)*upper(3)-lu(i,k,4)*upper(4))
            lu(i,j,2)=lu(i,j,2)-(lu(i,k,1)*upper(2)+lu(i,k,2)*upper(1) &
                     +lu(i,k,3)*upper(4)-lu(i,k,4)*upper(3))
            lu(i,j,3)=lu(i,j,3)-(lu(i,k,1)*upper(3)-lu(i,k,2)*upper(4) &
                     +lu(i,k,3)*upper(1)+lu(i,k,4)*upper(2))
            lu(i,j,4)=lu(i,j,4)-(lu(i,k,1)*upper(4)+lu(i,k,2)*upper(3) &
                     -lu(i,k,3)*upper(2)+lu(i,k,4)*upper(1))
          end do
        end do
      end do
      trailing=n-last
      if (trailing == 0) cycle
      ! Solve the unit-lower panel system for U12, preserving quaternion multiplication order.
      do j=last+1,n
        do k=first,last
          upper=lu(k,j,:)
          do h=first,k-1
            upper=upper-multiply(lu(k,h,:),lu(h,j,:))
          end do
          lu(k,j,:)=upper
        end do
      end do
      ! Four real component planes require sixteen real BLAS matrix products.
      do component=1,4
        do left=1,4
          right=right_component(left,component)
          call dgemm('N','N',trailing,trailing,width,update_sign(left,component), &
               lu(last+1,first,left),n,lu(first,last+1,right),n,1.0_real64,lu(last+1,last+1,component),n)
        end do
      end do
    end do
  end subroutine

  subroutine quaternion_solve_adjoint(n,lu,pivots,rhs)
    integer, intent(in) :: n, pivots(n)
    real(real64), intent(in) :: lu(n,n,4)
    real(real64), intent(inout) :: rhs(n,4)
    real(real64) :: value(4), swap(4), scaled_pivot(4)
    integer :: i, j, pivot_exponent, value_exponent

    if (qa16_quaternion_solve_adjoint(n,lu,pivots,rhs) == 0) return
    ! P*A=L*U implies A^H=U^H*L^H*P. Solve the two adjoint triangular systems.
    do i=1,n
      value=rhs(i,:)
      if (qa16_adjoint_update(n,0,i-1,lu(1,i,1),rhs,value) /= 0) then
        do j=1,i-1
          value=value-multiply(conjugate(lu(j,i,:)),rhs(j,:))
        end do
      end if
      ! Power-of-two scaling avoids overflowing an intermediate reciprocal or RHS quotient.
      pivot_exponent=exponent(maxval(abs(lu(i,i,:))))
      value_exponent=exponent(maxval(abs(value)))
      scaled_pivot=scale(lu(i,i,:),-pivot_exponent)
      value=scale(value,-value_exponent)
      rhs(i,:)=scale(multiply(scaled_pivot/sum(scaled_pivot*scaled_pivot),value), &
           value_exponent-pivot_exponent)
    end do
    do i=n,1,-1
      value=rhs(i,:)
      if (qa16_adjoint_update(n,i,n-i,lu(1,i,1),rhs,value) /= 0) then
        do j=i+1,n
          value=value-multiply(conjugate(lu(j,i,:)),rhs(j,:))
        end do
      end if
      rhs(i,:)=value
    end do
    do i=n,1,-1
      swap=rhs(i,:)
      rhs(i,:)=rhs(pivots(i),:)
      rhs(pivots(i),:)=swap
    end do
  end subroutine

  ! P*A=L*U: solve A*x=rhs for nrhs right-hand sides rhs(r,:,:), quaternion components along the last dimension.
  ! With A=Q^H as qa_lap3ddlp_fit_r64 factors it, this is the transpose of the fit's real system md*x=f, RRQ's
  ! MD'\Oadd for the rows of all targets at once. The triangles are split in halves,
  !   [L11 0; L21 L22] x = b:  x1 = L11^-1 b1,  b2 <- b2 - L21 x1,  x2 = L22^-1 b2,
  ! down to diagonal blocks, so that nearly all the work is the products b2 - L21 x1.
  subroutine quaternion_solve(n,nrhs,lu,pivots,rhs)
    integer, intent(in) :: n, nrhs, pivots(n)
    real(real64), intent(in) :: lu(n,n,4)
    real(real64), intent(inout) :: rhs(nrhs,n,4)
    integer, parameter :: leaf_size=8, eight_product_width=16
    real(real64), allocatable :: value(:,:), lu_blocks(:,:,:), rhs_blocks(:,:,:), half_products(:,:,:)
    integer :: i, c, ld

    if (n<=0 .or. nrhs<=0) return
    if (qa16_quaternion_solve(n,nrhs,lu,pivots,rhs) == 0) return
    allocate(value(nrhs,4))
    do i=1,n
      if (pivots(i) == i) cycle
      do c=1,4
        value(:,1)=rhs(:,i,c)
        rhs(:,i,c)=rhs(:,pivots(i),c)
        rhs(:,pivots(i),c)=value(:,1)
      end do
    end do
    ! Forward with L, then backward with U. Rounding the split to four rows leaves either half at most n/2+2 rows.
    ! Both triangular passes and all recursion levels share the same buffers.
    ld=n/2+2
    ! For small systems pass an allocated, zero-width workspace.
    if (ld<eight_product_width) ld=0
    ! P1 and P2 reuse the first slot while their paired results wait in slots 2 and 3.
    allocate(lu_blocks(ld,ld,3),rhs_blocks(nrhs,ld,3),half_products(nrhs,ld,4))
    call solve_triangle(nrhs,value,n,rhs,1,n,.true.)
    call solve_triangle(nrhs,value,n,rhs,1,n,.false.)

  contains

    ! Explicit shapes let the compiler vectorize across right-hand sides.
    recursive subroutine solve_triangle(nrhs,value,n,rhs,lo,hi,lower)
      integer, intent(in) :: nrhs, n, lo, hi
      real(real64), intent(inout) :: value(nrhs,4), rhs(nrhs,n,4)
      logical, intent(in) :: lower
      integer :: mid, first, last, stride, row, j, pivot_exponent
      real(real64) :: q(4), scaled_pivot(4)

      if (qa16_quaternion_leaf(n,nrhs,lo,hi,lower,lu,rhs) == 0) return
      if (hi-lo+1>leaf_size) then
        mid=lo-1+4*((hi-lo+1+4)/8)
        if (lower) then
          call solve_triangle(nrhs,value,n,rhs,lo,mid,.true.)
          call update_block(n,nrhs,ld,rhs,half_products,lo,mid-lo+1,mid+1,hi-mid)
          call solve_triangle(nrhs,value,n,rhs,mid+1,hi,.true.)
        else
          call solve_triangle(nrhs,value,n,rhs,mid+1,hi,.false.)
          call update_block(n,nrhs,ld,rhs,half_products,mid+1,hi-mid,lo,mid-lo+1)
          call solve_triangle(nrhs,value,n,rhs,lo,mid,.false.)
        end if
        return
      end if

      ! Unit lower leaves run forward. Upper leaves run backward and divide
      ! on the left by the diagonal pivot after subtracting the solved rows.
      if (lower) then
        first=lo+1
        last=hi
        stride=1
      else
        first=hi
        last=lo
        stride=-1
      end if
      do row=first,last,stride
        value=rhs(:,row,:)
        do j=merge(lo,row+1,lower),merge(row-1,hi,lower)
          q=lu(row,j,:)
          value(:,1)=value(:,1)-q(1)*rhs(:,j,1)+q(2)*rhs(:,j,2)+q(3)*rhs(:,j,3)+q(4)*rhs(:,j,4)
          value(:,2)=value(:,2)-q(1)*rhs(:,j,2)-q(2)*rhs(:,j,1)-q(3)*rhs(:,j,4)+q(4)*rhs(:,j,3)
          value(:,3)=value(:,3)-q(1)*rhs(:,j,3)+q(2)*rhs(:,j,4)-q(3)*rhs(:,j,1)-q(4)*rhs(:,j,2)
          value(:,4)=value(:,4)-q(1)*rhs(:,j,4)-q(2)*rhs(:,j,3)+q(3)*rhs(:,j,2)-q(4)*rhs(:,j,1)
        end do
        if (lower) then
          rhs(:,row,:)=value
        else
          pivot_exponent=exponent(maxval(abs(lu(row,row,:))))
          scaled_pivot=scale(lu(row,row,:),-pivot_exponent)
          q=scale(conjugate(scaled_pivot)/sum(scaled_pivot*scaled_pivot),-pivot_exponent)
          rhs(:,row,1)=q(1)*value(:,1)-q(2)*value(:,2)-q(3)*value(:,3)-q(4)*value(:,4)
          rhs(:,row,2)=q(1)*value(:,2)+q(2)*value(:,1)+q(3)*value(:,4)-q(4)*value(:,3)
          rhs(:,row,3)=q(1)*value(:,3)-q(2)*value(:,4)+q(3)*value(:,1)+q(4)*value(:,2)
          rhs(:,row,4)=q(1)*value(:,4)+q(2)*value(:,3)-q(3)*value(:,2)+q(4)*value(:,1)
        end if
      end do
    end subroutine solve_triangle

    ! Subtract LU(dst,src) * RHS(src) in quaternion order. The RHS index
    ! runs fastest in storage, so DGEMM computes each transposed product.
    ! Eight real products replace sixteen where the block is wide enough to pay for the sums.
    subroutine update_block(n,nrhs,ld,rhs,half_products,src,width,dst,rows)
      integer, intent(in) :: n, nrhs, ld, src, width, dst, rows
      real(real64), intent(inout) :: rhs(nrhs,n,4), half_products(nrhs,ld,4)
      integer :: component, left, right, j, k
      real(real64) :: s, t, u, v

      if (width<eight_product_width) then
        do component=1,4
          do left=1,4
            right=right_component(left,component)
            call dgemm('N','T',nrhs,rows,width,update_sign(left,component),rhs(1,src,right),nrhs, &
                       lu(dst,src,left),n,1.0_real64,rhs(1,dst,component),nrhs)
          end do
        end do
        return
      end if

      ! Pack both signs together. In P1:P4 the complementary LU and RHS
      ! factors belong to different products. Store each where it will be used.
      ! P1 = (d-c)(y-z), P2 = (a+b)(w+x), P3 = (a-b)(y+z), P4 = (c+d)(w-x).
      call qa_pack_pair(rows,width,n,ld,lu(dst,src,4),lu(dst,src,3),lu_blocks(:,:,3),lu_blocks(:,:,1))
      call qa_pack_pair(nrhs,width,nrhs,nrhs,rhs(1,src,3),rhs(1,src,4),rhs_blocks(:,:,2),rhs_blocks(:,:,1))
      associate(lu_pack=>lu_blocks(:,:,1),rhs_pack=>rhs_blocks(:,:,1))
        call dgemm('N','T',nrhs,rows,width,-1.0_real64,rhs_pack,nrhs,lu_pack,ld,1.0_real64,rhs(1,dst,1),nrhs)
      end associate
      call qa_pack_pair(rows,width,n,ld,lu(dst,src,1),lu(dst,src,2),lu_blocks(:,:,1),lu_blocks(:,:,2))
      call qa_pack_pair(nrhs,width,nrhs,nrhs,rhs(1,src,1),rhs(1,src,2),rhs_blocks(:,:,1),rhs_blocks(:,:,3))
      associate(lu_pack=>lu_blocks(:,:,1),rhs_pack=>rhs_blocks(:,:,1))
        call dgemm('N','T',nrhs,rows,width,-1.0_real64,rhs_pack,nrhs,lu_pack,ld,1.0_real64,rhs(1,dst,2),nrhs)
      end associate
      associate(lu_pack=>lu_blocks(:,:,2),rhs_pack=>rhs_blocks(:,:,2))
        call dgemm('N','T',nrhs,rows,width,-1.0_real64,rhs_pack,nrhs,lu_pack,ld,1.0_real64,rhs(1,dst,3),nrhs)
      end associate
      associate(lu_pack=>lu_blocks(:,:,3),rhs_pack=>rhs_blocks(:,:,3))
        call dgemm('N','T',nrhs,rows,width,-1.0_real64,rhs_pack,nrhs,lu_pack,ld,1.0_real64,rhs(1,dst,4),nrhs)
      end associate

      ! P5 through P8 are shared. Fold the factor of one half into DGEMM.
      ! P5,P6 use (b+d)(x+y), (b-d)(x-y). P7,P8 use (a+c)(w-z), (a-c)(w+z).
      call qa_pack_pair(rows,width,n,ld,lu(dst,src,2),lu(dst,src,4),lu_blocks(:,:,1),lu_blocks(:,:,2))
      call qa_pack_pair(nrhs,width,nrhs,nrhs,rhs(1,src,2),rhs(1,src,3),rhs_blocks(:,:,1),rhs_blocks(:,:,2))
      associate(lu_pack=>lu_blocks(:,:,1),rhs_pack=>rhs_blocks(:,:,1))
        call dgemm('N','T',nrhs,rows,width,0.5_real64,rhs_pack,nrhs,lu_pack,ld,0.0_real64,half_products(1,1,1),nrhs)
      end associate
      associate(lu_pack=>lu_blocks(:,:,2),rhs_pack=>rhs_blocks(:,:,2))
        call dgemm('N','T',nrhs,rows,width,0.5_real64,rhs_pack,nrhs,lu_pack,ld,0.0_real64,half_products(1,1,2),nrhs)
      end associate
      call qa_pack_pair(rows,width,n,ld,lu(dst,src,1),lu(dst,src,3),lu_blocks(:,:,1),lu_blocks(:,:,2))
      call qa_pack_pair(nrhs,width,nrhs,nrhs,rhs(1,src,1),rhs(1,src,4),rhs_blocks(:,:,2),rhs_blocks(:,:,1))
      associate(lu_pack=>lu_blocks(:,:,1),rhs_pack=>rhs_blocks(:,:,1))
        call dgemm('N','T',nrhs,rows,width,0.5_real64,rhs_pack,nrhs,lu_pack,ld,0.0_real64,half_products(1,1,3),nrhs)
      end associate
      associate(lu_pack=>lu_blocks(:,:,2),rhs_pack=>rhs_blocks(:,:,2))
        call dgemm('N','T',nrhs,rows,width,0.5_real64,rhs_pack,nrhs,lu_pack,ld,0.0_real64,half_products(1,1,4),nrhs)
      end associate

      do j=1,rows
        do k=1,nrhs
          s=half_products(k,j,1)+half_products(k,j,2)
          t=half_products(k,j,3)+half_products(k,j,4)
          u=half_products(k,j,1)-half_products(k,j,2)
          v=half_products(k,j,3)-half_products(k,j,4)
          rhs(k,dst+j-1,1)=rhs(k,dst+j-1,1)+(s-t)
          rhs(k,dst+j-1,2)=rhs(k,dst+j-1,2)+(s+t)
          rhs(k,dst+j-1,3)=rhs(k,dst+j-1,3)-(u+v)
          rhs(k,dst+j-1,4)=rhs(k,dst+j-1,4)-(u-v)
        end do
      end do
    end subroutine update_block
  end subroutine quaternion_solve

  ! plus = a+b and minus = a-b of two (rows,cols) blocks: the factors of the eight-product quaternion multiplication.
  subroutine qa_pack_pair(rows,cols,ld,ldp,a,b,plus,minus)
    integer, intent(in) :: rows, cols, ld, ldp
    real(real64), intent(in) :: a(ld,*), b(ld,*)
    real(real64), intent(inout) :: plus(ldp,*), minus(ldp,*)
    integer :: j

    if (qa16_pack_pair(rows,cols,ld,ldp,a,b,plus,minus) == 0) return
    do j=1,cols
      plus(:rows,j)=a(:rows,j)+b(:rows,j)
      minus(:rows,j)=a(:rows,j)-b(:rows,j)
    end do
  end subroutine

  pure function multiply(a,b) result(c)
    real(real64), intent(in) :: a(:), b(:)
    real(real64) :: c(4)
    c(1)=a(1)*b(1)-a(2)*b(2)-a(3)*b(3)-a(4)*b(4)
    c(2)=a(1)*b(2)+a(2)*b(1)+a(3)*b(4)-a(4)*b(3)
    c(3)=a(1)*b(3)-a(2)*b(4)+a(3)*b(1)+a(4)*b(2)
    c(4)=a(1)*b(4)+a(2)*b(3)-a(3)*b(2)+a(4)*b(1)
  end function

  pure function conjugate(a) result(b)
    real(real64), intent(in) :: a(:)
    real(real64) :: b(4)
    b=[a(1),-a(2),-a(3),-a(4)]
  end function
end module
