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
  use, intrinsic :: iso_c_binding, only: c_bool, c_f_pointer, c_loc, c_ptr, c_null_ptr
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
  use qa8_gpu_mod
  use qa8_sto3d_mod, qa_sto3d_fit => qa8_sto3d_fit, qa_sto3d_fit_map => qa8_sto3d_fit_map, &
       qa_sto3d_build_fit_map_r64 => qa8_sto3d_build_fit_map_r64
  use qa4_gemm_mod
  use qa4_lap3d_mod, only: order4_tables, qa_lap3d_fit_nodes => qa4_lap3d_fit_nodes
  implicit none
  private
  ! Steps 4 and 7 for every order and operator. Matrix assembly fits a unit density for each node.
  public :: qa_build_fit_r64, qa_build_fit_map_r64, qa_translate_edge_integrand_r64, qa_edge_translate_r64
  type, public :: qa_tables                                  ! the tables of one order, and its sizes for each ikernel
    integer :: nv=0,nr=0,ng=0,ncorr=0                        ! patch nodes, edge samples, weights and corrections of an edge
    integer :: nd(13)=0,nf(13)=0,nc(13)=0                    ! reals of a density, most densities to fit, results at a target
    integer :: nfit(13)=0,nmap(13)=0                         ! reals of a patch's fit, for the apply and for the matrix
    integer :: ngpu(13)=0                                    ! and in FP32 on Metal, 0 where there is no code
    type(c_ptr) :: gpu=c_null_ptr                            ! the GPU's tables
    integer :: nbd=0,nroot=0,swap=0                          ! edge nodes of the fits, 3*nroot, and where tgl starts in the samples
    real(real64), pointer, contiguous :: tgl(:)=>null(),wgl(:)=>null()
    ! Order 16: the reference triangle's nodes and what the iterative fit needs of them.
    real(real64), pointer, contiguous :: refxy(:,:)=>null(),poly2(:,:)=>null(),zref_inv(:,:)=>null()
    real(real64), pointer, contiguous :: dxi(:,:)=>null(),deta(:,:)=>null()
    real(real64), pointer, contiguous :: fit_order(:,:,:)=>null()                                ! order 8
    real(real64), pointer, contiguous :: edge_p(:,:)=>null(),du(:,:)=>null(),dv(:,:)=>null()     ! order 4
    ! Orders 16 and 8, for the matrix: the Koornwinder modes at the nodes, back from the nodes, the even modes first, and the
    ! halves of that for the pairs of nodes that a reflection swaps.
    real(real64), pointer, contiguous :: koorn_v(:,:)=>null(),koorn_u(:,:)=>null()
    real(real64), pointer, contiguous :: koorn_u_even(:,:)=>null(),koorn_u_odd(:,:)=>null()
    integer, pointer, contiguous :: koorn_order(:)=>null(),koorn_pair_a(:)=>null(),koorn_pair_b(:)=>null()
  end type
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
  ! The same at order 4, for nc densities at once. A caller names the order on its use line:
  !   use quatapprox, only: qa_lap3ddlp_translate_edge_integrand_r64 => qa4_lap3ddlp_translate_edge_integrand_r64
  public :: qa4_lap3ddlp_translate_edge_integrand_r64, qa4_lap3dslp_translate_edge_integrand_r64
  public :: qa4_lap3dslpn_translate_edge_integrand_r64, qa4_lap3ddlpn_translate_edge_integrand_r64
  public :: qa4_lap3ddlpnn_translate_edge_integrand_r64, qa4_sto3d_translate_edge_integrand_r64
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
  interface qa_sto3d_translate_edge_integrand_r64
    procedure qa8_sto3d_translate_edge_integrand_r64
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
  subroutine qa4_lap3ddlp_translate_edge_integrand_r64(m, tx, sxbd, dsxbd, nc, a, tgl, w1, omega, pot, moments)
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
    if (qa4_lap3ddlp_translate_edge_integrand(m,tx,sxbd,dsxbd,nc,a,harmonic_index,harmonic_value,adjoint_first, &
         adjoint_term,adjoint_value,tgl,w1,omega,moments,pot) == 0) return
    ! In a block: arrays sized by m or nc come from the heap at its entry.
    block
      real(real64) :: v1(12,m), rows(m,nsource,4)

      call edge_weights(m,tx,sxbd,dsxbd,tgl,w1,v1,moments=moments)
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
  subroutine qa4_lap3dslpn_translate_edge_integrand_r64(m, tx, sxbd, dsxbd, nc, a, tgl, w1, omega, grad, moments)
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
    if (qa4_lap3dslpn_translate_edge_integrand(m,tx,sxbd,dsxbd,nc,a,harmonic_index,harmonic_value,adjoint_first, &
         adjoint_term,adjoint_value,tgl,w1,omega,moments,grad) == 0) return
    block
      real(real64) :: v1(12,m), rows(m,nsource,4), q(4)

      call edge_weights(m,tx,sxbd,dsxbd,tgl,w1,v1,moments=moments)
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
  subroutine qa4_lap3dslp_translate_edge_integrand_r64(m, tx, sxbd, dsxbd, nc, c, tgl, w1, omega, pot, moments)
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
    if (qa4_lap3dslp_translate_edge_integrand(m,tx,sxbd,dsxbd,nc,c,tgl,w1,omega,nm,moments,pot) == 0) return
    block
      real(real64) :: v1(12,m), row(nbasis)

      call edge_weights(m,tx,sxbd,dsxbd,tgl,w1,v1,moments=moments)
      do j=1,m
        call harmonic_rows(tx(:,j),sxbd,dsxbd,v1(:,j),omega(j),row)
        pot(:,j)=matmul(row,c)
      end do
    end block
  end subroutine

  ! 4 pi times the gradient of the DLP: grad J, by components, densities and
  ! targets. The weights w1, the roots and the K3 remainder's moments are
  ! those of qa_lap3ddlp_translate_edge_integrand_r64. For c of the SLP leave out
  ! rfc, troot and correction: phi is 0 on the patch, and dropping the edge
  ! integral of the fit's phi over R^3, noise that grows as 1/distance to an
  ! edge, gives the SLP's gradient from the weights w1 alone, or from the
  ! moments(4,3,m) in place of w1. The DLP's gradient takes moments(10,3,m)
  ! with int t^k/R^3 dt, k=0:5, for the pairs with rfc < 4, and then troot,
  ! correction and w1 hold those with rfc = 4 alone, one after the other, as
  ! linepot_build_ssq_weights_r64 leaves them with nq.
  subroutine qa4_lap3ddlpn_translate_edge_integrand_r64(m, tx, sxbd, dsxbd, nc, c, tgl, rfc, troot, correction, &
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
    if (qa4_lap3ddlpn_translate_edge_integrand(m,tx,sxbd,dsxbd,nc,c,tgl,rfc,troot,correction,w1,omega,moments,grad) == 0) return
    block
      real(real64) :: v1(12,m), v3(3,12,m), row(nbasis)
      real(real64) :: dc(nbasis,nc,3), phi(nc,12), dphi(3,nc,12), h(nbasis)

      if (present(correction)) then
        call edge_weights(m,tx,sxbd,dsxbd,tgl,w1,v1,rfc,troot,correction,v3,moments=moments)
      else
        call edge_weights(m,tx,sxbd,dsxbd,tgl,w1,v1,moments=moments)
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
  subroutine qa4_lap3ddlpnn_translate_edge_integrand_r64(m, tx, sxbd, dsxbd, nc, c, tgl, rfc, troot, correction, &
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
    if (qa4_lap3ddlpnn_translate_edge_integrand(m,tx,sxbd,dsxbd,nc,c,tgl,rfc,troot,correction,w1,omega,moments,hess) == 0) return
    block
      real(real64) :: v1(12,m), v3(3,12,m), vr(3,12,m), v5(5,12,m), row(nbasis)
      real(real64) :: dc(nbasis,nc,3), ddc(nbasis,nc,3,3), phi(nc,12), dphi(3,nc,12), tphi(3,nc,12), ddphi(3,3,nc,12)
      real(real64) :: h(nbasis)

      call edge_weights(m,tx,sxbd,dsxbd,tgl,w1,v1,rfc,troot,correction,v3,vr,v5,moments)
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
  ! weights w1, the roots and remainders of qa_lap3ddlpn_translate_edge_integrand_r64
  ! and the solid angle omega as in qa_lap3dslp_translate_edge_integrand_r64. The SLP
  ! takes w1 alone, or the moments of qa_lap3dslp_translate_edge_integrand_r64 in its
  ! place, and a depth of 2 is the DLPn's. moments with a depth of 1 are those
  ! of qa_lap3ddlpn_translate_edge_integrand_r64. The DLPn's go on with int t^k/R^3 dt
  ! and int t^k/R^5 dt, k=0:7, as its terms over R^5 are of higher degree.
  subroutine qa4_sto3d_translate_edge_integrand_r64(ikernel, m, tx, tnx, sxbd, dsxbd, nc, c, e, v, tgl, rfc, troot, depth, &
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
    if (qa4_sto3d_translate_edge_integrand(ikernel,m,tx,tnx,sxbd,dsxbd,nc,c,e,v,tgl,rfc,troot,correction, &
         w1,omega,moments,u) == 0) return
    block
      real(real64) :: v1(nb,m), row(nbasis), b(0:3)

      call edge_weights(m,tx,sxbd,dsxbd,tgl,w1,v1,moments=moments)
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
        call edge_sums(1,m,tx,sxbd,dsxbd,nc,v,tgl,rfc,troot,depth,correction,w1,u,moments=moments)
      case (QA4_STO3DSLPN)
        call edge_sums(2,m,tx,sxbd,dsxbd,nc,v,tgl,rfc,troot,depth,correction,w1,u,tnx,moments)
      case (QA4_STO3DDLPN)
        call edge_sums(3,m,tx,sxbd,dsxbd,nc,v,tgl,rfc,troot,depth,correction,w1,u,tnx,moments)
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
    call qa4_sto3d_translate_edge_integrand_r64(ikernel,m,tx,tnx,sxbd,dsxbd,3*nsource,c,e,v,tgl,rfc,troot,depth,correction, &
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

  ! Step 4 of the apply: fit the nf densities f of each patch in its frame.
  !   DLP and its derivatives   q = [f, 0]
  !   SLP, SLPn                 q = [0, f R n], n on the side around which the edges wind. The SLP also needs a potential.
  ! Order 4 has harmonic fits instead of quaternion ones for all but the Laplace DLP and SLPn: phi = f and dphi/dn = 0 for the
  ! DLP, phi = 0 and dphi/dn = -f for the SLP. The Helmholtz operators are Laplace ones here, with nf densities. So is the matrix,
  ! but for Stokes, which has fits of its own and does not look at f.
  subroutine qa_build_fit_r64(ikernel,ref,device,npatches,frame,nv,sx,snx,rts,rps,r_vert,nr,edge,deriv,nd,nf,f,fit,info)
    use iso_c_binding, only: c_int, c_int32_t, c_int64_t
    integer, intent(in) :: ikernel
    type(qa_tables), intent(in) :: ref
    integer, intent(in) :: device,npatches
    real(real64), intent(in) :: frame(13,npatches)           ! rotation, origin and scale
    integer, intent(in) :: nv
    real(real64), intent(in) :: sx(3,nv,npatches),snx(3,nv,npatches),rts(3,nv,npatches),rps(3,nv,npatches),r_vert(3,3,npatches)
    integer, intent(in) :: nr
    real(real64), intent(in) :: edge(3,nr,3,npatches),deriv(3,nr,3,npatches)
    integer, intent(in) :: nd,nf
    real(real64), intent(in) :: f(nd,nv,nf,npatches)
    real(real64), intent(out), target :: fit(merge(ref%nmap(ikernel),ref%nfit(ikernel),nf>1),npatches)
    integer, intent(out) :: info
    real(real64) :: rot(3,3),origin(3),alpha,orientation,sxt(3,136),normal(3,136),local_edge(3,48),local_deriv(3,48)
    real(real64) :: ft(3,136),area(3),y(3),dy(3)             ! all as large as order 16 needs
    real(real64), allocatable :: q(:,:,:)                                ! orders 16 and 8
    real(real64), allocatable :: md(:,:),lu(:,:,:),fm(:,:),b(:,:,:)      ! order 16
    complex(real64), allocatable :: h(:,:)
    integer :: pivots(136)
    type(qa_sto3d_fit) :: fit8
    type(qa_sto3d_fit_map), pointer :: map8
    integer(c_int32_t) :: bad
    logical :: slp,slpn
    integer :: e,i,k,l,m,n,p

    if (device/=0) then                                      ! the GPU: frame has the edges too
      info=qa8_gpu_build_fit_r64(ikernel,nv,npatches,frame,f,fit,ref%gpu)
      return
    end if
    info=0
    slp=ikernel==3.or.ikernel==7
    slpn=ikernel==2.or.ikernel==8
    n=nv
    if (nv/=10.and.ikernel<10) allocate(q(4,nv,nf))
    if (nv==136.and.ikernel<10) then
      allocate(md(4*n,4*n),lu(n,n,4),fm(merge(n,0,slp),n),b(nf,n,4))
      if (slp) allocate(h(nmodes,n))
    end if
    do p=1,npatches
      rot(:,1)=frame(1:3,p); rot(:,2)=frame(4:6,p); rot(:,3)=frame(7:9,p); origin=frame(10:12,p); alpha=frame(13,p)
      do i=1,nv
        y=sx(:,i,p)-origin
        sxt(:,i)=alpha*(rot(:,1)*y(1)+rot(:,2)*y(2)+rot(:,3)*y(3))
      end do
      if (nv==10.and.ikernel==1) then                        ! the nodes alone
        if (nf==1) call qa4_lap3ddlp_build_fit_r64(sxt,f(1,:,1,p),fit(1,p))
        if (nf>1) call qa_lap3ddlp_build_fit_map_r64(sxt,fit(1,p))
        cycle
      end if
      ! The area vector int y x dy/2 of the closed edge, times 2, tells on which side of the patch the normals are.
      area=0
      do e=1,3
        do i=1,size(ref%tgl)
          y=edge(:,ref%swap+i,e,p)-edge(:,ref%swap+1,1,p)
          dy=deriv(:,ref%swap+i,e,p)
          area=area+ref%wgl(i)*[y(2)*dy(3)-y(3)*dy(2),y(3)*dy(1)-y(1)*dy(3),y(1)*dy(2)-y(2)*dy(1)]
        end do
      end do
      orientation=sign(1._real64,dot_product(area,sum(snx(:,:,p),dim=2)))
      do i=1,nv
        dy=snx(:,i,p)
        normal(:,i)=orientation*(rot(:,1)*dy(1)+rot(:,2)*dy(2)+rot(:,3)*dy(3))
      end do
      do e=1,3
        do i=1,ref%nroot
          y=edge(:,i,e,p)-origin; dy=deriv(:,i,e,p)
          local_edge(:,(e-1)*ref%nroot+i)=alpha*(rot(:,1)*y(1)+rot(:,2)*y(2)+rot(:,3)*y(3))
          local_deriv(:,(e-1)*ref%nroot+i)=alpha*(rot(:,1)*dy(1)+rot(:,2)*dy(2)+rot(:,3)*dy(3))
        end do
      end do
      if (ikernel>=10) then
        do i=1,nv
          ft(:,i)=rot(:,1)*f(1,i,1,p)+rot(:,2)*f(2,i,1,p)+rot(:,3)*f(3,i,1,p)
        end do
        select case (nv+merge(1,0,nf>1))
        case (136)
          call qa16_sto3d_build_fit_r64(ikernel,sxt,normal,local_edge,ft,fit(1,p),info)
        case (137)
          call qa16_sto3d_build_fit_map_r64(ikernel,sxt,normal,local_edge,local_deriv,ref,fit(1,p),info)
        case (37)
          call c_f_pointer(c_loc(fit(217,p)),map8)
          call qa_sto3d_build_fit_map_r64(int(ikernel,c_int),sxt,normal,ref%fit_order,ref%koorn_u,ref%koorn_v, &
               int(ref%nbd,c_int64_t),local_edge,local_deriv,map8,bad)
          fit(:216,p)=reshape([sxt(:,:36),normal(:,:36)],[216])      ! step 7 needs the nodes too
          info=bad
        case (36)
          call qa8_sto3d_build_fit_r64(int(ikernel,c_int),sxt,normal,ref%fit_order,ft,int(ref%nbd,c_int64_t),local_edge, &
               local_deriv, &
               fit8,bad)
          fit(:,p)=[fit8%coef,fit8%line]
          info=bad
        case default
          stokes4: block
            real(real64) :: ru(3,10),rv(3,10)

            do i=1,10
              y=alpha*rts(:,i,p); dy=alpha*rps(:,i,p)
              ru(:,i)=rot(:,1)*y(1)+rot(:,2)*y(2)+rot(:,3)*y(3)
              rv(:,i)=rot(:,1)*dy(1)+rot(:,2)*dy(2)+rot(:,3)*dy(3)
            end do
            if (nf>1) then                                   ! the kernel of step 7 fits all densities by itself
              fit(:,p)=reshape([sxt(:,:10),normal(:,:10),ru,rv],[120])
            else                                             ! c(3,0:3,25), e(3,0:3,12) and v(5,12)
              call qa4_sto3d_build_fit_r64(ikernel,sxt,normal,ru,rv,local_edge,local_deriv,ref%du,ref%dv,ref%edge_p,1,ft, &
                   fit(1,p),fit(301,p),fit(445,p))
            end if
          end block stokes4
        end select
        if (info/=0) return
        cycle
      end if
      if (ref%nv/=10) then
        if (slp.or.slpn) then
          do k=1,nf
            do i=1,nv
              q(:,i,k)=[0._real64,normal(:,i)*f(1,i,k,p)]
            end do
          end do
        else
          q(1,:,:)=f(1,:,:,p); q(2:,:,:)=0
        end if
      end if
      select case (ref%nv)
      case (136)
        ! Solve Q a = q at the nodes, Q the gradients of the harmonics there. One Laplace density may take GMRES. The single
        ! layer's potential comes from a second fit, Q g = -F a with the harmonics F = Im h of order m > 0.
        ! Laplace: fit = a(4,136), then g. Helmholtz: a(136,nf) by components, then g; for the SLPn the seven sums of the
        ! components that the eight products of a quaternion multiplication take.
        call qa_lap3ddlp_build_matrix_r64(sxt,md)
        if (slp) then
          call qa_solid_harmonics_r64(int(n,int64),sxt,h)
          do l=1,nterms
            do m=1,l
              fm(:,l*(l-1)/2+m)=aimag(h(l*l+l+m+1,:))
            end do
          end do
        end if
        if (ikernel<6.and.nf==1) then
          call qa_lap3d_fit_density_r64(md,transpose(q(:,:,1)),.not.(slp.or.slpn),.true.,slp, &
               alpha*matmul(rot,r_vert(:,:,p)-spread(origin,2,3)),sxt,ref%refxy,ref%poly2,ref%zref_inv,ref%dxi,ref%deta, &
               fm,lu,pivots,fit(4*n+1,p),fit(1,p),info)
          if (info/=0) return
          cycle
        end if
        lu(:,:,1)=0
        do i=1,3
          lu(:,:,i+1)=md(i*n+1:(i+1)*n,:n)
        end do
        call quaternion_factor(n,lu,pivots,info)
        if (info/=0) return
        do i=1,4
          b(:,:,i)=transpose(q(i,:,:))
        end do
        call quaternion_solve(n,nf,lu,pivots,b)
        do k=1,nf
          m=n*(k-1)
          if (slpn) then
            m=m+1
            fit(m       :m+n-1       ,p)=b(k,:,1)+b(k,:,2)
            fit(m+  n*nf:m+n-1+  n*nf,p)=b(k,:,3)+b(k,:,4)
            fit(m+2*n*nf:m+n-1+2*n*nf,p)=b(k,:,2)-b(k,:,1)
            fit(m+3*n*nf:m+n-1+3*n*nf,p)=b(k,:,2)+b(k,:,3)
            fit(m+4*n*nf:m+n-1+4*n*nf,p)=b(k,:,2)-b(k,:,3)
            fit(m+5*n*nf:m+n-1+5*n*nf,p)=b(k,:,1)-b(k,:,4)
            fit(m+6*n*nf:m+n-1+6*n*nf,p)=b(k,:,1)+b(k,:,4)
          else
            do i=1,4
              fit(4*m+(i-1)*n+1:4*m+i*n,p)=b(k,:,i)
            end do
          end if
        end do
        if (slp) then
          do i=1,4
            call dgemm('T','T',nf,n,n,-1._real64,fit((i-1)*n+1,p),4*n,fm,n,0._real64,b(1,1,i),nf)
          end do
          call quaternion_solve(n,nf,lu,pivots,b)
          do k=1,nf
            do i=1,4
              fit(4*n*(nf+k-1)+(i-1)*n+1:4*n*(nf+k-1)+i*n,p)=b(k,:,i)
            end do
          end do
        end if
      case (36)
        if (slp) then
          call qa_lap3dslp_build_fit_r64(int(nf,int64),sxt,ref%fit_order,q,fit(1,p),fit(400*nf+1,p),info)
        else
          call qa_lap3ddlp_build_fit_r64(int(nf,int64),sxt,ref%fit_order,q,fit(1,p),info)
        end if
      case default
        if (ikernel==2) then
          if (nf==1) then
            do i=1,nv
              ft(:,i)=-f(1,i,1,p)*normal(:,i)
            end do
            call qa_lap3dslpn_build_fit_r64(sxt,1,ft,fit(1,p))
          else
            ! The fit to -n at node k alone is that to 1 there times the quaternion [0,-n].
            vector4: block
              real(real64) :: map(4,10,10)

              call qa_lap3ddlp_build_fit_map_r64(sxt,map)
              do k=1,nf
                y=-normal(:,k)
                do i=1,10
                  l=4*(i-1)+40*(k-1)
                  fit(l+1:l+4,p)=[-sum(map(2:,i,k)*y),map(1,i,k)*y(1)+map(3,i,k)*y(3)-map(4,i,k)*y(2), &
                      map(1,i,k)*y(2)+map(4,i,k)*y(1)-map(2,i,k)*y(3),map(1,i,k)*y(3)+map(2,i,k)*y(2)-map(3,i,k)*y(1)]
                end do
              end do
            end block vector4
          end if
        else
          order4: block
            real(real64) :: rhs(25,nf)                       ! the values, the normal derivatives and those on the edges

            do k=1,nf
              rhs(:,k)=0
              if (slp.or.slpn) then
                rhs(11:20,k)=-f(1,:,k,p)
              else
                rhs(:10,k)=f(1,:,k,p)
                do i=1,10
                  do l=1,5
                    rhs(20+l,k)=rhs(20+l,k)+ref%edge_p(qa_lap3d_fit_nodes(l),i)*f(1,i,k,p)
                  end do
                end do
              end if
            end do
            call qa_lap3d_build_fit_r64(sxt,normal,local_edge,nf,rhs,fit(1,p))
          end block order4
        end if
      end select
      if (info/=0) return
    end do
  end subroutine

  ! Order 16 of Stokes in the patch's frame, where the nodes sx, the normals snx, the edge nodes sxbd and the density f are. The
  ! four operators are sums of Laplace ones, with c the mean node, r = x-y and C[q] of the top of this file:
  !   SLP    2 u = S[f] + grad S[(y-c).f] - (x-c)_j grad S[f_j]
  !   DLP    u = D[f] - vec C[(y-x)_j grad_s f_j] + (1/(4 pi)) int_edges (y-x).f r x dl/|r|^3
  !   SLPn   t = (a.grad) S[f] + vec C[W[(y-x).a f]] + edges, W[v] = grad_s(n.v) + (div_s v - (div_s n) n.v) n
  !   DLPn   the same with g = n_j grad_s f_j - (div_s f) n in place of f, twice W, and - grad_s f_j
  ! grad_s is the surface gradient, from a first fit of f and n, for the DLPn also of g. layerpot16's sto3d_close.f90 derives them.
  ! fit has the ncol columns (544,ncol) that the moments of the target multiply, 3 more for the SLP's potential or f, n and g at
  ! the 48 edge nodes, and c.
  subroutine qa16_sto3d_build_fit_r64(ikernel,sx,snx,sxbd,f,fit,info)
    integer, intent(in) :: ikernel
    real(real64), intent(in) :: sx(3,nsource),snx(3,nsource),sxbd(3,48),f(3,nsource)
    real(real64), intent(out) :: fit(*)
    integer, intent(out) :: info
    integer, parameter :: n=nsource
    ! The vector component q of C[Q a] has a times a conjugate unit: column 4 (q-1)+k is sgn(k,q) a(:,from(k,q)).
    integer, parameter :: from(4,3)=reshape([2,1,4,3, 3,4,1,2, 4,3,2,1],[4,3])
    integer, parameter :: sgn(4,3)=reshape([1,-1,-1,1, 1,1,-1,-1, 1,-1,1,-1],[4,3])
    real(real64), allocatable :: md(:,:),lu(:,:,:),fm(:,:),b(:,:,:)
    real(real64) :: grads(3,n,9),grad(n,3,3),values(48,3),a(4,n,3),fe(9,48),c(3),g(3,n),v(3),w(3),kappa,s,div,t
    complex(real64), allocatable :: h(:,:)
    integer :: pivots(n),at,first,i,j,k,l,m,pass,q
    logical :: dlpn

    allocate(md(4*n,4*n),lu(n,n,4))
    call qa_lap3ddlp_build_matrix_r64(sx,md)
    lu(:,:,1)=0
    do i=1,3
      lu(:,:,i+1)=md(i*n+1:(i+1)*n,:n)
    end do
    call quaternion_factor(n,lu,pivots,info)
    if (info/=0) return
    c=sum(sx,dim=2)/n
    dlpn=ikernel==13

    ! The surface gradients at the nodes and the values on the edges of f, for the SLPn and DLPn of n, and for the DLPn of g: from
    ! fits of the three components one by one, or of all three as [0, v].
    do pass=1,merge(0,merge(1,merge(3,2,dlpn),ikernel==10),ikernel==11)
      select case (pass)
      case (1); g=f
      case (2); g=snx
      case (3)
        do k=1,n
          div=grads(1,k,1)+grads(2,k,2)+grads(3,k,3)
          g(:,k)=matmul(grads(:,k,:3),snx(:,k))-div*snx(:,k)
        end do
      end select
      first=3*pass-2
      if (allocated(b)) deallocate(b)
      if (pass==2.or.pass==1.and.ikernel==12) then
        allocate(b(1,n,4))
        b(1,:,1)=0; b(1,:,2:)=transpose(g)
        call quaternion_solve(n,1,lu,pivots,b)
        do q=1,3
          do k=1,4
            a(k,:,q)=sgn(k,q)*b(1,:,from(k,q))
          end do
        end do
      else
        allocate(b(3,n,4))
        b(:,:,1)=g; b(:,:,2:)=0
        call quaternion_solve(n,3,lu,pivots,b)
        do q=1,3
          a(:,:,q)=transpose(b(q,:,:))
        end do
      end if
      if (ikernel==10) then
        do i=1,3
          fit(4*n*(11+i)+1:4*n*(12+i))=reshape(b(i,:,:),[4*n])
        end do
      end if
      call qa_fit_trace3(int(n+48,int64),reshape([sx,sxbd],[3,n+48]),a,grad,values)
      do i=1,3
        do k=1,n
          v=grad(k,:,i)
          grads(:,k,first+i-1)=v-dot_product(snx(:,k),v)*snx(:,k)
        end do
        fe(first+i-1,:)=values(:,i)
      end do
    end do

    ! The densities of the layers, and their fits: the vector part of C in the first 12 columns.
    m=merge(4,7,ikernel<=11)
    if (allocated(b)) deallocate(b)
    allocate(b(m,n,4))
    b(:,:,1)=0
    select case (ikernel)
    case (11)
      ! [0, sigma n] for the components of f and (y-c).f
      do k=1,n
        do q=1,3
          b(:,k,q+1)=[f(:,k),dot_product(sx(:,k)-c,f(:,k))]*snx(q,k)
        end do
      end do
    case (10)
      do k=1,n
        do q=1,3
          b(q,k,2:4)=grads(:,k,q)
        end do
        b(4,k,2:4)=matmul(grads(:,k,:3),sx(:,k)-c)
      end do
    case default
      do k=1,48
        fe(4:6,k)=fe(4:6,k)/norm2(fe(4:6,k))
      end do
      if (.not.dlpn) g=f
      ! W of g, then the densities of the three directions of a and of a.grad.
      t=merge(2,1,dlpn)
      i=merge(6,0,dlpn)                                      ! grads(:,:,i+1:i+3) are g's
      do k=1,n
        s=dot_product(snx(:,k),g(:,k))
        kappa=grads(1,k,4)+grads(2,k,5)+grads(3,k,6)
        w=matmul(grads(:,k,i+1:i+3),snx(:,k))+matmul(grads(:,k,4:6),g(:,k)) &
            +(grads(1,k,i+1)+grads(2,k,i+2)+grads(3,k,i+3)-kappa*s)*snx(:,k)
        b(1,k,2:4)=w
        do q=1,3
          v=g(q,k)*snx(:,k)
          if (dlpn) v=v-grads(:,k,q)
          b(q+4,k,2:4)=v
          v=v+t*((sx(q,k)-c(q))*w-2*snx(q,k)*s*snx(:,k))
          v(q)=v(q)+t*s
          b(q+1,k,2:4)=v
        end do
      end do
    end select
    call quaternion_solve(n,m,lu,pivots,b)
    do i=1,4
      do q=1,3
        do k=1,4
          l=n*(12*(i-1)+4*(q-1)+k-1)
          fit(l+1:l+n)=sgn(k,q)*b(i,:,from(k,q))
        end do
      end do
    end do

    ! (a.grad) S has a on the derivative and not on the density: column 3 j+i takes component j of density i.
    do i=1,m-4
      do j=1,3
        do k=1,4
          l=n*(4*(3*j+i-1)+k-1)
          fit(l+1:l+n)=fit(l+1:l+n)+sgn(k,j)*b(i+4,:,from(k,j))
        end do
      end do
    end do

    ! The SLP's potentials of the first three: Q G = -F D, with the harmonics F = Im h of order m > 0.
    at=4*n*merge(15,12,ikernel<=11)                          ! where the columns end
    if (ikernel==11) then
      allocate(fm(n,n),h(nmodes,n))
      call qa_solid_harmonics_r64(int(n,int64),sx,h)
      do l=1,nterms
        do m=1,l
          fm(:,l*(l-1)/2+m)=aimag(h(l*l+l+m+1,:))
        end do
      end do
      do i=1,3
        fit(at+4*n*(i-1)+1:at+4*n*i)=reshape(b(i,:,:),[4*n])
      end do
      b=reshape(b(:3,:,:),[3,n,4])
      do q=1,4
        g=b(:,:,q)
        call dgemm('N','T',3,n,n,-1._real64,g,3,fm,n,0._real64,b(1,1,q),3)
      end do
      call quaternion_solve(n,3,lu,pivots,b)
      do i=1,3
        fit(4*n*(11+i)+1:4*n*(12+i))=reshape(b(i,:,:),[4*n])
      end do
      at=at+12*n
    else
      i=merge(3,merge(9,6,dlpn),ikernel==10)
      fit(at+1:at+i*48)=reshape(fe(:i,:),[i*48])
      at=at+i*48
    end if
    fit(at+1:at+3)=c
  end subroutine

  ! The same for the matrix: the Koornwinder modes of the density in place of f, for each of its three directions.
  !   K = H e_b, H v = Im(conj(M) C [0,v]), are the rows of C[.] for the moments M of a target and the fits C of the modes. qp has
  !   the sums of the parts of C for the eight real products of conj(M) C.
  ! After qp, (136,136,8), fit has
  !   SLP    the fits D and G of the potential, (544,136) each,
  !   DLP    the modes' surface gradients at the nodes, (3,136,136), and their values on the edges, (48,136),
  !   SLPn   W[f] at the nodes, (3,136,3,136), and n.f and (dy x n).f on the edges, (2,48,3,136),
  !   DLPn   W[g], then g at the nodes, both as W[f], n.g and (dy x n).g on the edges, then grad_s f and f on the edges as the DLP
  !          has, all for the density at each node and not for the modes,
  ! and last the nodes and their normals.
  subroutine qa16_sto3d_build_fit_map_r64(ikernel,sx,snx,sxbd,dsxbd,ref,fit,info)
    integer, intent(in) :: ikernel
    real(real64), intent(in) :: sx(3,nsource),snx(3,nsource),sxbd(3,48),dsxbd(3,48)
    type(qa_tables), intent(in) :: ref
    real(real64), intent(out), target :: fit(ref%nmap(ikernel))
    integer, intent(out) :: info
    integer, parameter :: n=nsource,nn=n*n
    integer, parameter :: from(4,3)=reshape([2,1,4,3, 3,4,1,2, 4,3,2,1],[4,3])      ! as in qa16_sto3d_build_fit_r64
    integer, parameter :: sgn(4,3)=reshape([1,-1,-1,1, 1,1,-1,-1, 1,-1,1,-1],[4,3])
    real(real64), allocatable :: md(:,:),lu(:,:,:),fm(:,:),b(:,:,:),bn(:,:,:),many(:,:,:),mgrad(:,:,:),mval(:,:),part(:,:)
    real(real64), allocatable, target :: mode_grad(:,:,:),mode_edge(:,:)
    real(real64), allocatable :: grad_g(:,:,:,:),edge_g(:,:)
    complex(real64), allocatable :: h(:,:)
    real(real64), pointer, contiguous :: qp(:,:,:),sgrad(:,:,:),sedge(:,:),dgrad(:,:,:),dedge(:,:)
    real(real64), pointer, contiguous :: w(:,:,:,:),g(:,:,:,:),val(:,:,:,:)
    real(real64) :: x(3,n+48),a(4,n,3),grad(n,3,3),values(48,3),gradn(3,3,n),kappa(n),en(3,48),dxn(3,48)
    real(real64) :: v(3),gv(3,3),gs(3),phi,q,div
    integer :: pivots(n),i,ip,im,j,k,l,m

    allocate(md(4*n,4*n),lu(n,n,4),b(n,n,4))
    call qa_lap3ddlp_build_matrix_r64(sx,md)
    lu(:,:,1)=0
    do i=1,3
      lu(:,:,i+1)=md(i*n+1:(i+1)*n,:n)
    end do
    call quaternion_factor(n,lu,pivots,info)
    if (info/=0) return
    b=0
    do k=1,n
      if (ikernel==11) then
        do i=1,3
          b(k,:,i+1)=snx(i,:)*ref%koorn_v(:,ref%koorn_order(k))
        end do
      else
        b(k,:,1)=ref%koorn_v(:,ref%koorn_order(k))
      end if
    end do
    call quaternion_solve(n,n,lu,pivots,b)
    qp(1:n,1:n,1:8)=>fit(:8*nn)
    qp(:,:,1)=transpose(b(:,:,3)+b(:,:,4)); qp(:,:,4)=transpose(b(:,:,3)-b(:,:,4))
    qp(:,:,2)=transpose(b(:,:,2)+b(:,:,1)); qp(:,:,3)=transpose(b(:,:,2)-b(:,:,1))
    qp(:,:,5)=transpose(b(:,:,2)+b(:,:,3)); qp(:,:,6)=transpose(b(:,:,2)-b(:,:,3))
    qp(:,:,7)=transpose(b(:,:,1)+b(:,:,4)); qp(:,:,8)=transpose(b(:,:,1)-b(:,:,4))
    l=ref%nmap(ikernel)
    fit(l-6*n+1:l)=reshape([sx,snx],[6*n])
    x(:,:n)=sx; x(:,n+1:)=sxbd

    if (ikernel==11) then
      ! Q G = -F D, with the harmonics F = Im h of order m > 0.
      do k=1,n
        fit(8*nn+4*n*(k-1)+1:8*nn+4*n*k)=reshape(b(k,:,:),[4*n])
      end do
      allocate(fm(n,n),h(nmodes,n))
      call qa_solid_harmonics_r64(int(n,int64),sx,h)
      do l=1,nterms
        do m=1,l
          fm(:,l*(l-1)/2+m)=aimag(h(l*l+l+m+1,:))
        end do
      end do
      do i=1,4
        call dgemm('T','T',n,n,n,-1._real64,fit(8*nn+(i-1)*n+1),4*n,fm,n,0._real64,b(1,1,i),n)
      end do
      call quaternion_solve(n,n,lu,pivots,b)
      do k=1,n
        fit(12*nn+4*n*(k-1)+1:12*nn+4*n*k)=reshape(b(k,:,:),[4*n])
      end do
      return
    end if

    if (ikernel/=12) then
      ! The surface gradients of the modes at the nodes, and the modes on the edges.
      if (ikernel==10) then
        sgrad(1:3,1:n,1:n)=>fit(8*nn+1:11*nn); sedge(1:48,1:n)=>fit(11*nn+1:11*nn+48*n)
      else
        allocate(mode_grad(3,n,n),mode_edge(48,n))
        sgrad=>mode_grad; sedge=>mode_edge
      end if
      do m=1,n,3
        a=0
        do i=1,min(3,n-m+1)
          a(:,:,i)=transpose(b(m+i-1,:,:))
        end do
        call qa_fit_trace3(int(n+48,int64),x,a,grad,values)
        do i=1,min(3,n-m+1)
          sedge(:,m+i-1)=values(:,i)
          do k=1,n
            v=grad(k,:,i)
            sgrad(:,k,m+i-1)=v-dot_product(snx(:,k),v)*snx(:,k)
          end do
        end do
      end do
      if (ikernel==10) return
    end if

    ! The surface gradient of the normal at the nodes, gradn(:,i,k) of its component i, and the normal on the edges.
    allocate(bn(1,n,4))
    bn(1,:,1)=0; bn(1,:,2:)=transpose(snx)
    call quaternion_solve(n,1,lu,pivots,bn)
    do i=1,3
      do k=1,4
        a(k,:,i)=sgn(k,i)*bn(1,:,from(k,i))
      end do
    end do
    call qa_fit_trace3(int(n+48,int64),x,a,grad,values)
    do k=1,48
      en(:,k)=values(k,:)/norm2(values(k,:))
      dxn(:,k)=[dsxbd(2,k)*en(3,k)-dsxbd(3,k)*en(2,k),dsxbd(3,k)*en(1,k)-dsxbd(1,k)*en(3,k),dsxbd(1,k)*en(2,k)-dsxbd(2,k)*en(1,k)]
    end do
    do k=1,n
      do i=1,3
        v=grad(k,:,i)
        gradn(:,i,k)=v-dot_product(snx(:,k),v)*snx(:,k)
      end do
      kappa(k)=gradn(1,1,k)+gradn(2,2,k)+gradn(3,3,k)
    end do

    w(1:3,1:n,1:3,1:n)=>fit(8*nn+1:17*nn)
    if (ikernel==12) then
      ! W[f] = grad_s(n.f) + (div_s f - kappa n.f) n for f = phi e_i, from the fits of [phi,0] and of [0,phi e_i].
      val(1:2,1:48,1:3,1:n)=>fit(17*nn+1:17*nn+288*n)
      allocate(many(4,n,4*n),mgrad(n,3,4*n),mval(48,4*n))
      do m=1,n
        many(:,:,m)=transpose(b(m,:,:))
        do i=1,3
          do k=1,4
            many(k,:,n+3*(m-1)+i)=sgn(k,i)*b(m,:,from(k,i))
          end do
        end do
      end do
      info=qa_sto_slpn_traces(48,x,many,mgrad,mval)
      if (info/=0) return
      do m=1,n
        l=n+3*(m-1)
        do i=1,3
          ip=mod(i,3)+1; im=mod(i+1,3)+1
          do k=1,48
            v(i)=mval(k,m); v(ip)=mval(k,l+im); v(im)=-mval(k,l+ip)
            val(1,k,i,m)=dot_product(en(:,k),v); val(2,k,i,m)=dot_product(dxn(:,k),v)
          end do
        end do
        do k=1,n
          do i=1,3
            v=mgrad(k,:,l+i)
            gv(:,i)=v-dot_product(snx(:,k),v)*snx(:,k)
          end do
          phi=ref%koorn_v(k,ref%koorn_order(m))
          v=mgrad(k,:,m)
          gs=v-dot_product(snx(:,k),v)*snx(:,k)
          do i=1,3
            ip=mod(i,3)+1; im=mod(i+1,3)+1
            w(:,k,i,m)=snx(i,k)*gs+snx(ip,k)*gv(:,im)-snx(im,k)*gv(:,ip)+phi*gradn(:,i,k) &
                +(gs(i)+gv(ip,im)-gv(im,ip)-kappa(k)*phi*snx(i,k))*snx(:,k)
          end do
        end do
      end do
      return
    end if

    ! The DLPn: g = sum_j n_j grad_s f_j - (div_s f) n for f = e_i at node m alone, then the same W of g.
    g(1:3,1:n,1:3,1:n)=>fit(17*nn+1:26*nn)
    val(1:2,1:48,1:3,1:n)=>fit(26*nn+1:26*nn+288*n)
    l=26*nn+288*n
    dgrad(1:3,1:n,1:n)=>fit(l+1:l+3*nn); dedge(1:48,1:n)=>fit(l+3*nn+1:l+3*nn+48*n)
    allocate(part(n,3*n),grad_g(3,n,3,n),edge_g(48,3*n))
    do m=1,n
      part(m,:n)=ref%koorn_u(ref%koorn_order(m),:)
    end do
    call dgemm('N','N',3*n,n,n,1._real64,sgrad,3*n,part,n,0._real64,dgrad,3*n)
    call dgemm('N','N',48,n,n,1._real64,sedge,48,part,n,0._real64,dedge,48)
    do m=1,n
      do k=1,n
        do i=1,3
          g(:,k,i,m)=snx(i,k)*dgrad(:,k,m)-dgrad(i,k,m)*snx(:,k)
        end do
      end do
    end do
    w=0; val=0
    do j=1,3
      do m=1,n
        do i=1,3
          part(:,3*(m-1)+i)=g(j,:,i,m)
        end do
      end do
      call dgemm('N','N',3*n,3*n,n,1._real64,dgrad,3*n,part,n,0._real64,grad_g,3*n)
      call dgemm('N','N',48,3*n,n,1._real64,dedge,48,part,n,0._real64,edge_g,48)
      do m=1,n
        do i=1,3
          do k=1,n
            q=g(j,k,i,m)
            div=grad_g(j,k,i,m)-kappa(k)*snx(j,k)*q
            w(:,k,i,m)=w(:,k,i,m)+snx(j,k)*grad_g(:,k,i,m)+q*gradn(:,j,k)+div*snx(:,k)
          end do
          do k=1,48
            val(1,k,i,m)=val(1,k,i,m)+en(j,k)*edge_g(k,3*(m-1)+i)
            val(2,k,i,m)=val(2,k,i,m)+dxn(j,k)*edge_g(k,3*(m-1)+i)
          end do
        end do
      end do
    end do
  end subroutine

  ! Step 4 of the matrix: the same for a density at each node, and for Stokes for each of its directions. Orders 16 and 8 fit
  ! the Koornwinder modes, the even ones first, and step 7 goes from these to the nodes.
  subroutine qa_build_fit_map_r64(ikernel,ref,device,npatches,frame,nv,sx,snx,rts,rps,r_vert,nr,edge,deriv,nin,fit,info)
    integer, intent(in) :: ikernel
    type(qa_tables), intent(in) :: ref
    integer, intent(in) :: device,npatches
    real(real64), intent(in) :: frame(13,npatches)
    integer, intent(in) :: nv
    real(real64), intent(in) :: sx(3,nv,npatches),snx(3,nv,npatches),rts(3,nv,npatches),rps(3,nv,npatches),r_vert(3,3,npatches)
    integer, intent(in) :: nr
    real(real64), intent(in) :: edge(3,nr,3,npatches),deriv(3,nr,3,npatches)
    integer, intent(in) :: nin
    real(real64), intent(out) :: fit(ref%nmap(ikernel),npatches)
    integer, intent(out) :: info
    real(real64), allocatable :: f(:,:,:)
    integer :: k,nd,nf,p
    info=-3
    if (device/=0) return
    info=0
    nd=ref%nd(ikernel); nf=nd*nv
    allocate(f(nd,nv,nf))
    if (nd==1) then
      do k=1,nv
        f(1,:,k)=0; f(1,k,k)=1
        if (nv/=10) f(1,:,k)=ref%koorn_v(:,ref%koorn_order(k))
      end do
    end if
    do p=1,npatches
      call qa_build_fit_r64(ikernel,ref,device,1,frame(1,p),nv,sx(1,1,p),snx(1,1,p),rts(1,1,p),rps(1,1,p),r_vert(1,1,p), &
           nr,edge(1,1,1,p),deriv(1,1,1,p),nd,nf,f,fit(1,p),info)
      if (info/=0) return
    end do
  end subroutine

  ! Step 7 of the apply: the fits moved to each target, and their integrals over the three edges, plus the solid angle's term.
  ! In the patch's frame, where lengths are alpha times as large: the values uc(:,i,k) of density i at the k-th near target,
  ! in the order of rfc and with the sign for the patch's own normals. nc = 1 is the potential, 3 its gradient, 6 its second
  ! derivatives xx, xy, xz, yy, yz, zz, and 4 the gradient and the potential.
  ! The weights of 1/R^p are the same at every order. The integrals of 1/R^3 of the DLP, SLP and SLPn become ones of 1/R by
  ! parts. Only the DLPn and DLPnn keep higher powers, and where rfc is 4 these take the remainders in correction.
  ! For the matrix, map=.true.: the fits are those of qa_build_fit_map_r64, and density i of uc is 1 at one node.
  subroutine qa_translate_edge_integrand_r64(ikernel,ref,device,npatches,local_start,m,tx,group,frame,qhat,nr,edge,deriv,nd,nf, &
      fit,rfc,troot,weff1,weff3,weff5,correction,nmoment,moments,omega,nc,uc,info,tnx,map,nclose,near_ids,tswap,wswap)
    use iso_c_binding, only: c_int
    use linepot_lap3d_edge_weights_mod, only: linepot_lap3ddlp_line_weights_r64, linepot_lap3ddlpnn_edge_weights_r64, &
         linepot8_lap3ddlpn_edge_weights_r64, linepot_sto3ddlp_edge_weights_r64, linepot_sto3dslpn_edge_weights_r64, &
         linepot_sto3ddlpn_edge_weights_r64
    integer, intent(in) :: ikernel
    type(qa_tables), intent(in) :: ref
    integer, intent(in) :: device,npatches
    integer(int64), intent(in) :: local_start(npatches+1),m   ! targets local_start(p) to local_start(p+1)-1 of patch p
    real(real64), intent(in) :: tx(3,m)
    integer, intent(in) :: group(m)                          ! 3 near the patch, 4 on it, the others are done
    real(real64), intent(in) :: frame(13,npatches),qhat(3,npatches)
    integer, intent(in) :: nr
    real(real64), intent(in) :: edge(3,nr,3,npatches),deriv(3,nr,3,npatches)
    integer, intent(in) :: nd,nf
    real(real64), intent(in), target :: fit(merge(ref%nmap(ikernel),ref%nfit(ikernel),nf>1),npatches)
    integer(int64), intent(in) :: rfc(3,m)
    complex(real64), intent(in) :: troot(3,m)
    real(real64), intent(in) :: weff1(ref%ng,3,m),weff3(ref%ng,3,m),weff5(ref%ng,3,m)
    complex(real64), intent(in) :: correction(ref%ncorr,3,m)
    integer, intent(in) :: nmoment
    real(real64), intent(in) :: moments(nmoment,3,m),omega(m)
    integer, intent(in) :: nc
    real(real64), intent(inout) :: uc(nc,nf,m)
    integer, intent(inout) :: info
    real(real64), intent(in), optional :: tnx(3,m)
    logical, intent(in), optional :: map
    integer(int64), optional, intent(inout) :: nclose(npatches),near_ids(m)
    ! Order 4: the swaps of step 5 as they are, in place of troot and weff1.
    complex(real64), optional, target, intent(in) :: tswap(3,m)
    real(real64), optional, target, intent(in) :: wswap(8,3,m)
    integer, parameter :: batch=256,large=2048               ! targets at once, as in steps 5 and 6. Large: order 16 of Laplace
    integer, parameter :: laplace(13)=[1,2,3,4,5, 1,3,2,4, 0,0,0,0]        ! 1 DLP, 2 SLPn, 3 SLP, 4 DLPn, 5 DLPnn, 0 Stokes
    integer, parameter :: orders(13)=[0,0,0,1,2, 0,0,0,1, 1,0,1,2]         ! 1 with 1/R^3, 2 also with 1/R^5
    real(real64), parameter :: pi=acos(-1._real64),tiny_r=1.e-60_real64
    real(real64) :: rot(3,3),origin(3),alpha,orientation,local_edge(3,48),local_deriv(3,48)
    real(real64), allocatable :: txc(:,:),txt(:,:),tnt(:,:)  ! a batch of targets. Not on the stack: MATLAB's threads have 512 kB
    integer(int64), allocatable :: ids(:)
    logical :: single,matrix
    integer(int64) :: at,j,k,mt
    integer :: e,i,l,nt,p,layer,order,most
    real(real64) :: area(3),y(3),dy(3)
    real(real64), allocatable :: edge_basis(:,:),line_basis(:,:,:),values(:,:)               ! order 16
    complex(real64), allocatable :: grad(:,:,:),h(:,:)

    if (device/=0) then                                      ! the GPU. No code yet: the matrix
      info=-3
      if (.not.present(map)) info=qa8_gpu_translate_edge_integrand_r64(ikernel,ref%nv,npatches,m,local_start,tx,group,frame,fit,rfc, &
          omega,uc,tnx,ref%gpu,troot,weff1,weff3)
      return
    end if
    info=-1
    if ((present(nclose).neqv.present(near_ids)).or.(present(tswap).neqv.present(wswap))) return
    info=0
    layer=laplace(ikernel); order=orders(ikernel)
    single=any(ikernel==[2,3,7,8,11,12])                     ! the single layers, which do not turn with the normals
    matrix=present(map)
    most=batch
    if (ref%nv==136.and.ikernel==11) most=120
    if (ref%nv==136.and.ikernel<6.and.nf==1) most=large
    most=int(min(int(most,int64),m))
    allocate(txc(3,most),txt(3,most),tnt(3,most),ids(most+1))
    do p=1,npatches
      rot(:,1)=frame(1:3,p); rot(:,2)=frame(4:6,p); rot(:,3)=frame(7:9,p); origin=frame(10:12,p); alpha=frame(13,p)
      ! The area vector int y x dy/2 of the closed edge, times 2, tells on which side of the patch the normals are.
      area=0
      do e=1,3
        do i=1,size(ref%tgl)
          y=edge(:,ref%swap+i,e,p)-edge(:,ref%swap+1,1,p)
          dy=deriv(:,ref%swap+i,e,p)
          area=area+ref%wgl(i)*[y(2)*dy(3)-y(3)*dy(2),y(3)*dy(1)-y(1)*dy(3),y(1)*dy(2)-y(2)*dy(1)]
        end do
      end do
      orientation=sign(1._real64,dot_product(area,qhat(:,p)))
      do e=1,3
        do i=1,ref%nroot
          y=edge(:,i,e,p)-origin; dy=deriv(:,i,e,p)
          local_edge(:,(e-1)*ref%nroot+i)=alpha*(rot(:,1)*y(1)+rot(:,2)*y(2)+rot(:,3)*y(3))
          local_deriv(:,(e-1)*ref%nroot+i)=alpha*(rot(:,1)*dy(1)+rot(:,2)*dy(2)+rot(:,3)*dy(3))
        end do
      end do
      if (present(nclose)) nclose(p)=0
      j=local_start(p); k=j                                  ! k: where the next near target goes
      do
        nt=0
        do while (j<local_start(p+1).and.nt<most)
          ids(nt+1)=j                                        ! it stays if it is near
          nt=nt+merge(1,0,group(j)>=3)
          j=j+1
        end do
        if (nt==0) exit
        if (present(near_ids)) then
          near_ids(k:k+nt-1)=ids(:nt); nclose(p)=k+nt-local_start(p)
        end if
        do i=1,nt
          txc(:,i)=tx(:,ids(i))
          y=txc(:,i)-origin
          txt(:,i)=alpha*(rot(:,1)*y(1)+rot(:,2)*y(2)+rot(:,3)*y(3))
        end do
        if (ikernel>=12) then
          do i=1,nt
            y=tnx(:,ids(i))
            tnt(:,i)=rot(:,1)*y(1)+rot(:,2)*y(2)+rot(:,3)*y(3)
          end do
        end if
        mt=nt; at=k
        associate(rfc=>rfc(:,k:k+nt-1),troot=>troot(:,k:k+nt-1),weff1=>weff1(:,:,k:k+nt-1),weff3=>weff3(:,:,k:k+nt-1), &
            weff5=>weff5(:,:,k:k+nt-1),correction=>correction(:,:,k:k+nt-1),omega=>omega(k:k+nt-1),uc=>uc(:,:,k:k+nt-1), &
            integrals=>moments(:,:,k:k+nt-1),edge=>edge(:,:,:,p),deriv=>deriv(:,:,:,p))
        select case (ref%nv)
        case (136)
          if (k==local_start(p)) then
            ! The harmonics' gradients at the edge nodes, and for Helmholtz the harmonics and their slopes along the edge.
            if (.not.allocated(edge_basis)) allocate(edge_basis(48,edge_width),grad(3,ncoeff,48),h(nmodes,48),values(48, &
                 value_width))
            call qa_lap3ddlp_build_edge_gradients_r64(48_int64,local_edge,grad)
            call qa_lap3ddlp_pack_edge_basis_r64(48_int64,grad,edge_basis)
            if (nf>1.or.ikernel==11) then
              call qa_solid_harmonics_r64(48_int64,local_edge,h)
              do l=1,nterms
                i=l*(l+1)/2
                values(:,i:i+l)=transpose(real(h(l*l+1:l*l+l+1,:),real64))
                values(:,ncoeff-1+i:ncoeff-1+i+l)=transpose(aimag(h(l*l+1:l*l+l+1,:)))
              end do
              if (nf>1.and..not.allocated(line_basis)) allocate(line_basis(48,nmodes-1,2))
              if (nf>1) call qa_lap3d_line_basis_r64(48_int64,local_deriv,edge_basis,values,line_basis)
            end if
          end if
          ! Order 16: from w_p = weff_p R^p, R in the original lengths.
          order16: block
            integer, parameter :: nbd=48,n=nsource
            real(real64) :: r,w1(16,3,nt),w3(16,3,nt),w5(16,3,nt),lambda(16),factor,gradomega(3,nt),hessomega(6,nt),d45,d67
            real(real64) :: grad3(3*max(order,1),nt),g1(nbd,nt),gas(nt),wp(merge(nt,0,nf>1.and.layer==2),n)
            integer(int64) :: mc
            real(real64), allocatable :: weights(:,:,:),moments(:,:,:),chi(:,:,:),rows(:,:),p7(:,:,:)
            logical :: swap(3,nt)
            integer :: i,k,c

            do k=1,nt
              do e=1,3
                do i=1,16
                  y=edge(:,i,e)-txc(:,k)
                  r=max(tiny_r,sqrt(y(1)**2+y(2)**2+y(3)**2))      ! norm2 is not vector code
                  w1(i,e,k)=weff1(i,e,k)*r
                  if (order>0.or.ikernel==11) w3(i,e,k)=weff3(i,e,k)*r**3
                  if (order>1) w5(i,e,k)=weff5(i,e,k)*r**5
                end do
              end do
            end do
            if (ikernel>=10) then
              if (matrix) then
                call qa16_sto3d_edge_translate_r64(ikernel,mt,txt,tnt,local_edge,local_deriv,edge_basis,values,ref, &
                     fit(1,p),rfc,troot,correction,w1,w3,w5,omega,uc)
              else
                call qa16_sto3d_translate_edge_integrand_r64(ikernel,mt,txt,tnt,local_edge,local_deriv,edge_basis,values, &
                     fit(1,p),ref%tgl, &
                     ref%wgl,rfc,troot,correction,w1,w3,w5,omega,uc)
              end if
              if (.not.single) uc=orientation*uc
              exit order16
            end if
            factor=merge(1._real64,-orientation,single)/(4*pi)
            if (order>0) then
              ! swap: the edges whose w1 serves every power, with the remainders in correction.
              swap=rfc==4.and.(aimag(troot)/=0.or.(order==2.and.abs(real(troot,real64))>1))
              lambda=sqrt((1-ref%tgl**2)*ref%wgl)*[((-1)**i,i=1,16)]
              allocate(weights(nbd,6*order-2,nt))
              call linepot_lap3ddlp_line_weights_r64(mt,order,txc(:,:nt),edge,local_deriv,rot,alpha,ref%tgl,lambda,swap,troot, &
                   correction(:order,:,:),w1,w3,w5,weights,gradomega,hessomega,info)
              if (info/=0) return
            end if

            if (ikernel<6.and.nf==1) then
              ! One harmonic polynomial per edge node holds both line terms.
              if (order>0) then
                call qa_lap3ddlp_line_derivatives_r64(mt,txt,48_int64,local_edge,local_deriv,edge_basis,fit(1,p),order, &
                     weights,omega, &
                     gradomega,grad3,hessomega)
                uc(:,1,:)=factor*grad3
              else if (layer==2) then
                call qa_lap3dslpn_line_r64(mt,txt,48_int64,local_edge,local_deriv,edge_basis,fit(1,p),w1,omega,grad3)
                uc(:,1,:)=factor*grad3
              else
                if (layer==3) then
                  call qa_lap3dsdlp_line_integrand_r64(mt,txt,48_int64,local_edge,local_deriv,edge_basis,fit(1,p),g1,gas, &
                       fit(4*n+1,p))
                else
                  call qa_lap3dsdlp_line_integrand_r64(mt,txt,48_int64,local_edge,local_deriv,edge_basis,fit(1,p),g1,gas)
                end if
                do k=1,nt
                  uc(1,1,k)=factor*(sum(g1(:,k)*reshape(w1(:,:,k),[nbd]))+gas(k)*omega(k))
                end do
              end if
              exit order16
            end if

            ! Helmholtz and the matrix: the weights moved back to moments of the coefficients, then times the nf fits.
            mc=nt*merge(nc,1,order>0)
            allocate(moments(mc,n,4),rows(nc*nt,nf))
            if (nc==4) then
              call qa_lap3ddlp_line_derivative_moments_r64(mt,order,txt,48_int64,local_edge,local_deriv,line_basis,weights,omega, &
                   gradomega,hessomega,moments(:3*nt,:,:),moments(3*nt+1:,:,:),apply=logical(.not.matrix,c_bool))
            else if (order>0) then
              call qa_lap3ddlp_line_derivative_moments_r64(mt,order,txt,48_int64,local_edge,local_deriv,line_basis,weights,omega, &
                   gradomega,hessomega,moments)
            else if (layer==3) then
              allocate(chi(nt,n,4))
              call qa_lap3dsdlp_line_moments_r64(mt,txt,48_int64,local_edge,local_deriv,line_basis,w1,omega,moments,chi, &
                   apply=logical(.not.matrix,c_bool))
            else
              call qa_lap3dsdlp_line_moments_r64(mt,txt,48_int64,local_edge,local_deriv,line_basis,w1,omega,moments, &
                   apply=logical(.not.matrix,c_bool))
            end if
            if (layer==2) then
              ! The vector part of conj(W) C in seven real products, by the sums of the components of C that fit has.
              allocate(p7(nt,nf,7))
              do c=1,7
                select case (c)
                case (1); wp=moments(:,:,1)-moments(:,:,2)
                case (2); wp=moments(:,:,1)+moments(:,:,2)
                case (3); wp=moments(:,:,3)+moments(:,:,4)
                case (4); wp=moments(:,:,2)+moments(:,:,4)
                case (5); wp=moments(:,:,2)-moments(:,:,4)
                case (6); wp=moments(:,:,1)-moments(:,:,3)
                case (7); wp=moments(:,:,1)+moments(:,:,3)
                end select
                call dgemm('N','N',nt,nf,n,factor*merge(1._real64,merge(-0.5_real64,0.5_real64,c<6),c<4),wp,nt, &
                     fit(n*nf*(c-1)+1,p),n, &
                     0._real64,p7(1,1,c),nt)
              end do
              do i=1,nf
                do k=1,nt
                  d45=p7(k,i,4)-p7(k,i,5)
                  d67=p7(k,i,6)-p7(k,i,7)
                  rows(k,i)=p7(k,i,1)-(p7(k,i,4)+p7(k,i,5)+p7(k,i,6)+p7(k,i,7))
                  rows(nt+k,i)=p7(k,i,2)+(d45+d67)
                  rows(2*nt+k,i)=p7(k,i,3)+(d45-d67)
                end do
              end do
            else if (layer==3) then
              call dgemm('N','N',nt,nf,4*n,factor,chi,nt,fit(1,p),4*n,0._real64,rows,nt)
              call dgemm('N','N',nt,nf,4*n,factor,moments,nt,fit(4*n*nf+1,p),4*n,1._real64,rows,nt)
            else
              call dgemm('N','N',nc*nt,nf,4*n,factor,moments,nc*nt,fit(1,p),4*n,0._real64,rows,nc*nt)
            end if
            if (matrix) call modes_to_nodes(ref,nc*nt,rows)
            do k=1,nt
              do i=1,nf
                uc(:,i,k)=rows(k::nt,i)
              end do
            end do
          end block order16
        case (36)
          ! Order 8: from the weights of 1/R^p in the frame's lengths.
          order8: block
            real(real64), parameter :: eye(3,3)=reshape([1,0,0,0,1,0,0,0,1],[3,3])
            real(real64) :: w1(8,3,nt),w3(8,3,merge(nt,0,order>0)),w5(8,3,merge(nt,0,order>1)),lambda(8)
            real(real64) :: line(24*merge(12,6,order>1)*merge(nt,0,order>0)),values(nc,nt)
            real(real64) :: dlp(nt,merge(nf,0,nc==4))
            real(real64), allocatable :: rows(:,:,:)
            type(qa_sto3d_fit) :: fit8
            type(qa_sto3d_fit_map), pointer :: map8
            integer(int64) :: n
            integer :: i,k

            n=nf
            if (nf>1.or.(ikernel>5.and.ikernel<10)) allocate(rows(merge(3,nc,nc==4),nt,nf))
            w1=weff1/alpha
            if (order>0) then
              w3=weff3/alpha**3
              lambda=[(sqrt((1-ref%tgl(i)**2)*ref%wgl(i))*(-1)**i,i=1,8)]
              if (order==2) w5=weff5/alpha**5
              if (ikernel==10) then
                call linepot_sto3ddlp_edge_weights_r64(mt,txt,local_edge,ref%tgl,lambda,rfc,troot,correction(:1,:,:),w1,w3,line)
              else if (ikernel==12) then
                call linepot_sto3dslpn_edge_weights_r64(mt,txt,tnt,local_edge,ref%tgl,lambda,rfc,troot,correction(:1,:,:), &
                     w1,w3,line)
              else if (ikernel==13) then
                call linepot_sto3ddlpn_edge_weights_r64(mt,txt,tnt,local_edge,ref%tgl,lambda,rfc,troot,correction,w1,w3,w5,line)
              else if (order==2) then
                call linepot_lap3ddlpnn_edge_weights_r64(mt,txt,local_edge,ref%tgl,lambda,rfc,troot,correction,w1,w3,w5,line)
              else
                call linepot8_lap3ddlpn_edge_weights_r64(mt,txt,local_edge,ref%tgl,lambda,rfc,troot,correction(:1,:,:),w1,w3,line)
              end if
            end if
            select case (merge(layer,6,layer>0)+merge(6,0,allocated(rows)))       ! 6 more for nf densities
            case (1)
              call qa8_lap3ddlp_translate_edge_integrand_r64(mt,txt,24_int64,local_edge,local_deriv,fit(1,p),w1,omega,values)
            case (2)
              call qa8_lap3dslpn_translate_edge_integrand_r64(mt,txt,24_int64,local_edge,local_deriv,fit(1,p),w1,omega,values)
            case (3)
              call qa8_lap3dslp_translate_edge_integrand_r64(mt,txt,24_int64,local_edge,local_deriv,fit(1,p),fit(401,p), &
                   w1,omega,values)
            case (4)
              call qa8_lap3ddlpn_translate_edge_integrand_r64(mt,txt,24_int64,local_edge,local_deriv,fit(1,p),w1,line,omega,values)
            case (5)
              call qa8_lap3ddlpnn_translate_edge_integrand_r64(mt,txt,24_int64,local_edge,local_deriv,fit(1,p),w1,line,omega,values)
            case (7)
              call qa8_lap3ddlp_edge_translate_r64(mt,txt,24_int64,local_edge,local_deriv,n,fit(1,p),w1,omega,rows)
            case (9)
              call qa8_lap3dslp_edge_translate_r64(mt,txt,24_int64,local_edge,local_deriv,n,fit(1,p),fit(400*nf+1,p),w1,omega,rows)
            case (8)
              call qa8_lap3dslpn_edge_translate_r64(mt,txt,24_int64,local_edge,local_deriv,n,fit(1,p),w1,omega,eye,rows)
            case (10)
              if (nc==4) then
                call qa8_lap3ddlpn_edge_translate_r64(mt,txt,24_int64,local_edge,local_deriv,n,fit(1,p),w1,line,omega,eye,rows,dlp)
              else
                call qa8_lap3ddlpn_edge_translate_r64(mt,txt,24_int64,local_edge,local_deriv,n,fit(1,p),w1,line,omega,eye,rows)
              end if
            case (11)
              call qa8_lap3ddlpnn_edge_translate_r64(mt,txt,24_int64,local_edge,local_deriv,fit(1,p),w1,line,omega,eye,rows)
            case (12)
              call c_f_pointer(c_loc(fit(217,p)),map8)
              call qa8_sto3d_edge_translate_r64(int(ikernel,c_int),mt,txt,tnt,24_int64,local_edge,local_deriv,fit(1,p),fit(109,p), &
                   ref%koorn_u,map8,w1,line,omega,eye,rows)
            case default
              fit8%coef=reshape(fit(:12*157,p),[12,157]); fit8%line=reshape(fit(12*157+1:,p),[36,8])
              call qa8_sto3d_translate_edge_integrand_r64(int(ikernel,c_int),mt,txt,tnt,24_int64,local_edge,local_deriv, &
                   fit8,w1,line,omega,values)
            end select
            if (allocated(rows)) then
              if (matrix.and.layer>0) then
                call modes_to_nodes(ref,size(rows,1)*nt,rows)
                if (nc==4) call modes_to_nodes(ref,nt,dlp)
              end if
              do k=1,nt
                do i=1,nf
                  uc(:size(rows,1),i,k)=rows(:,k,i)
                  if (nc==4) uc(4,i,k)=dlp(k,i)
                end do
              end do
            else
              uc(:,1,:)=values
            end if
            if (.not.single) uc=orientation*uc
          end block order8
        case default
          ! Order 4: scale the moments from step 6 to the frame's lengths. Swaps need the packed
          ! roots, remainders and weights w1 = weff1 R only for the higher powers.
          order4: block
            real(real64), allocatable, target :: scaled(:)
            real(real64) :: factor,x(8,3),r(8)
            real(real64), allocatable, target :: packed(:,:)
            complex(real64), allocatable, target :: roots(:)
            complex(real64) :: c(2*3*batch)                  ! c(order,l) of pair l
            real(real64), pointer, contiguous :: moments(:,:,:),w1(:,:)
            complex(real64), pointer, contiguous :: z(:)
            integer :: k,l,np

            allocate(scaled(3*nmoment*nt)); moments(1:nmoment,1:3,1:nt)=>scaled
            moments(:4,:,:)=integrals(:4,:,:)*(1/alpha)
            if (order>0) then
              np=merge(8,6,ikernel==13)
              moments(5:4+np,:,:)=integrals(5:4+np,:,:)*(1/alpha**3)
              if (order>1) moments(5+np:,:,:)=integrals(5+np:,:,:)*(1/alpha**5)
            end if
            if (present(tswap)) then
              w1(1:8,1:3*nt)=>wswap(:,:,at:at+nt-1); z(1:3*nt)=>tswap(:,at:at+nt-1)
              do l=0,merge(3*nt,0,order>0)-1
                c(order*l+1:order*(l+1))=correction(:order,mod(l,3)+1,l/3+1)
              end do
            else
              allocate(packed(8,3*nt),roots(3*nt)); w1=>packed; z=>roots
              l=0
              do e=1,3
                x=transpose(edge(:,ref%swap+1:ref%swap+8,e))
                do k=1,nt
                  if (rfc(e,k)<4) cycle
                  l=l+1
                  z(l)=troot(e,k); c(order*(l-1)+1:order*l)=correction(:order,e,k)
                  r=sqrt((x(:,1)-txc(1,k))**2+(x(:,2)-txc(2,k))**2+(x(:,3)-txc(3,k))**2)
                  w1(:,l)=weff1(:,e,k)*(r+tiny_r)
                end do
              end do
            end if
            factor=1/(4*pi)
            select case (ikernel)
            case (1)
              call qa4_lap3ddlp_translate_edge_integrand_r64(mt,txt,local_edge,local_deriv,nf,fit(1,p),ref%tgl,w1,omega,uc,moments)
              factor=-factor
            case (2)
              call qa4_lap3dslpn_translate_edge_integrand_r64(mt,txt,local_edge,local_deriv,nf,fit(1,p),ref%tgl,w1,omega, &
                   uc,moments)
              factor=-factor
            case (3,6,7)
              call qa4_lap3dslp_translate_edge_integrand_r64(mt,txt,local_edge,local_deriv,nf,fit(1,p),ref%tgl,w1,omega, &
                   uc,moments)
            case (4)
              call qa4_lap3ddlpn_translate_edge_integrand_r64(mt,txt,local_edge,local_deriv,nf,fit(1,p),ref%tgl,rfc,z,c, &
                   w1,omega,uc,moments)
            case (9)                                         ! the gradient, and in uc(4,:,:) the DLP itself
              both: block
                real(real64) :: values(3,nf,nt),dlp(nf,nt)

                call qa4_lap3ddlpn_translate_edge_integrand_r64(mt,txt,local_edge,local_deriv,nf,fit(1,p),ref%tgl,rfc,z,c, &
                     w1,omega,values,moments)
                call qa4_lap3dslp_translate_edge_integrand_r64(mt,txt,local_edge,local_deriv,nf,fit(1,p),ref%tgl,w1,omega, &
                     dlp,moments)
                uc(:3,:,:)=values; uc(4,:,:)=dlp
              end block both
            case (5)
              call qa4_lap3ddlpnn_translate_edge_integrand_r64(mt,txt,local_edge,local_deriv,nf,fit(1,p),ref%tgl,rfc,z,c, &
                   w1,omega,uc,moments)
            case (8)
              call qa4_lap3ddlpn_translate_edge_integrand_r64(mt,txt,local_edge,local_deriv,nf,fit(1,p),ref%tgl,w1=w1,omega=omega, &
                   grad=uc,moments=moments)
            case default
              if (matrix) then
                call qa4_sto3d_edge_translate_r64(ikernel,mt,txt,tnt,fit(1,p),fit(31,p),fit(61,p),fit(91,p),local_edge, &
                     local_deriv,ref%du,ref%dv,ref%edge_p,ref%tgl,rfc,z,order,c,w1,omega,uc,moments)
              else
                call qa4_sto3d_translate_edge_integrand_r64(ikernel,mt,txt,tnt,local_edge,local_deriv,1,fit(1,p),fit(301,p), &
                     fit(445,p), &
                     ref%tgl,rfc,z,order,c,w1,omega,uc,moments)
              end if
              if (ikernel==11) factor=factor/2
            end select
            if (.not.single) factor=orientation*factor
            uc=factor*uc
          end block order4
        end select
        end associate
        if (info/=0) return
        k=k+nt
      end do
    end do
  end subroutine

  ! Order 16 of Stokes, from the fit of qa16_sto3d_build_fit_r64: moments of the scalar DLP at each target, times its columns,
  ! put together with x-c and the target's normal a, plus the edge terms of f, n and g with 1/R^3 and 1/R^5.
  ! Where rfc is 4 and the root is not real, both take the weights of 1/R and the remainder at the root z, to which r, dl, f, n, g
  ! and R^2/|t-z|^2 are interpolated one by one: the numerators have factors of r that are small only near the target.
  subroutine qa16_sto3d_translate_edge_integrand_r64(ikernel,m,tx,tnx,sxbd,dsxbd,edge_basis,edge_values,fit,tgl,wgl, &
       rfc,troot,correction,w1,w3,w5,omega,u)
    integer, intent(in) :: ikernel
    integer(int64), intent(in) :: m,rfc(3,m)
    real(real64), intent(in) :: tx(3,m),tnx(3,m),sxbd(3,16,3),dsxbd(3,16,3),edge_basis(48,edge_width),edge_values(48,value_width)
    real(real64), intent(in) :: fit(*),tgl(16),wgl(16),w1(16,3,m),w3(16,3,m),w5(16,3,m),omega(m)
    complex(real64), intent(in) :: troot(3,m),correction(2,3,m)
    real(real64), intent(out) :: u(3,m)
    integer, parameter :: n=nsource,traces(10:13)=[3,0,6,9]  ! of f, n and g on the edges
    real(real64), parameter :: pi=acos(-1._real64)
    real(real64), allocatable :: moments(:,:,:),chi(:,:,:),val(:,:)
    real(real64) :: w3t(16,3,m),f0_weights(16,3,3,m),lambda(16),dist2(16),fe(9,16,3),c(3),xc(3),a(3),line(3,m)
    real(real64) :: r(3),dy(3),rxd(3),q(3),f(3),nn(3),g(3),ra,rr,wk
    complex(real64) :: z,iz(16),ell(16),de(16),proj(3),rz(3),dz(3),fz(9),cz(3),qz(3),kz(3),hz,moment
    complex(real64) :: rp(3),dp(3),fp(3),cp(3),hp,raz,fcz,eta,ngd
    logical :: swap(3,m)
    integer(int64) :: j
    integer :: e,k,l,ncol,at,anchor,nt

    nt=int(m)
    ncol=merge(15,12,ikernel<=11)
    at=4*n*ncol+merge(12*n,0,ikernel==11)
    l=traces(ikernel)
    fe(:l,:,:)=reshape(fit(at+1:at+l*48),[l,16,3])
    c=fit(at+l*48+1:at+l*48+3)
    line=0; f0_weights=0; w3t=w3
    swap=rfc==4.and.aimag(troot)/=0
    lambda=sqrt((1-tgl**2)*wgl)*[((-1)**k,k=1,16)]
    do j=1,m
      a=tnx(:,j)
      do e=1,3
        ! The numerator has two factors r. They vanish at a real root outside the edge, so that the weights of 1/R serve alone.
        if (rfc(e,j)==4.and.(swap(e,j).or.abs(real(troot(e,j),real64))>1)) w3t(:,e,j)=w1(:,e,j)
        if (.not.swap(e,j)) cycle
        z=troot(e,j)
        dist2=(real(z,real64)-tgl)**2+aimag(z)**2
        iz=(conjg(z)-tgl)/dist2
        ell=lambda*iz
        anchor=maxloc(real(ell)**2+aimag(ell)**2,dim=1)
        ell=ell/sum(ell)
        rz=0; dz=0; hz=0
        do k=1,16
          r=sxbd(:,k,e)-tx(:,j)
          rz=rz+ell(k)*r
          dz=dz+ell(k)*dsxbd(:,k,e)
          hz=hz+ell(k)*(sum(r*r)/dist2(k))
        end do
        ! Restore r(z).r(z)=0.
        r=real(rz,real64)-aimag(rz)*(sum(real(rz,real64)*aimag(rz))/sum(aimag(rz)**2))
        rz=cmplx(r*sqrt(sum(aimag(rz)**2)/max(sum(r*r),1.0e-32_real64*sum(aimag(rz)**2))),aimag(rz),real64)
        ! The remainder of 1/R^3 for the fits, and for the edge terms below.
        moment=correction(1,e,j)/(hz*sqrt(hz))/aimag(z)
        proj=rz*(sum(rz*dz)*moment)
        do k=1,3
          f0_weights(:,e,k,j)=aimag(ell*proj(k))
        end do
        if (ikernel==11) cycle
        fz(:l)=matmul(fe(:l,:,e),ell)
        cz=[rz(2)*dz(3)-rz(3)*dz(2),rz(3)*dz(1)-rz(1)*dz(3),rz(1)*dz(2)-rz(2)*dz(1)]
        select case (ikernel)
        case (10)
          line(:,j)=line(:,j)+aimag(sum(rz*fz(:3))*moment*cz)
        case (12)
          qz=[fz(5)*fz(3)-fz(6)*fz(2),fz(6)*fz(1)-fz(4)*fz(3),fz(4)*fz(2)-fz(5)*fz(1)]
          line(:,j)=line(:,j)+aimag(sum(rz*a)*moment*(sum(qz*dz)*rz-sum(fz(4:6)*fz(:3))*cz))
        case (13)
          ! Also the remainder of 1/R^5, with the derivatives at z of all its factors.
          de=ell*(sum(ell*iz)-iz)
          de(anchor)=0
          de(anchor)=-sum(de)
          rp=0; dp=0; fp=0; hp=0
          do k=1,16
            rp=rp+de(k)*(sxbd(:,k,e)-sxbd(:,anchor,e))
            dp=dp+de(k)*(dsxbd(:,k,e)-dsxbd(:,anchor,e))
            fp=fp+de(k)*(fe(:3,k,e)-fe(:3,anchor,e))
            hp=hp+de(k)*(sum((sxbd(:,k,e)-tx(:,j))**2)/dist2(k))
          end do
          cp=[rp(2)*dz(3)-rp(3)*dz(2),rp(3)*dz(1)-rp(1)*dz(3),rp(1)*dz(2)-rp(2)*dz(1)] &
              +[rz(2)*dp(3)-rz(3)*dp(2),rz(3)*dp(1)-rz(1)*dp(3),rz(1)*dp(2)-rz(2)*dp(1)]
          kz=[fz(5)*fz(9)-fz(6)*fz(8),fz(6)*fz(7)-fz(4)*fz(9),fz(4)*fz(8)-fz(5)*fz(7)]
          ngd=sum(kz*dz)
          qz=[dz(2)*fz(3)-dz(3)*fz(2),dz(3)*fz(1)-dz(1)*fz(3),dz(1)*fz(2)-dz(2)*fz(1)]
          raz=sum(rz*a)
          fcz=sum(fz(:3)*cz)
          kz=raz*qz+sum(a*qz)*rz-sum(a*cz)*fz(:3)-sum(a*fz(:3))*cz &
              -2*raz*(ngd*rz-sum(fz(4:6)*fz(7:9))*cz)
          eta=correction(1,e,j)/cmplx(0,2*aimag(z),real64)
          line(:,j)=line(:,j)+aimag(moment*aimag(z)*kz &
              -6/(hz*hz*sqrt(hz))*((correction(2,e,j)-aimag(eta)/aimag(z))*raz*fcz*rz &
              +eta*(sum(rp*a)*fcz*rz+raz*(sum(fp*cz)+sum(fz(:3)*cp))*rz+raz*fcz*rp-2.5_real64*hp/hz*raz*fcz*rz)))/aimag(z)
        end select
      end do
    end do

    allocate(moments(m,n,4),val(m,ncol))
    if (ikernel==11) then
      allocate(chi(m,n,4))
      call qa16_lap3dslp_edge_translate_r64(m,tx,48_int64,sxbd,dsxbd,edge_basis,edge_values,w1,w3t,omega,moments,chi,f0_weights, &
           apply=.true._c_bool)
    else
      call qa16_lap3ddlp_edge_translate_r64(m,tx,48_int64,sxbd,dsxbd,edge_basis,w1,w3t,omega,moments,f0_weights,apply=.true._c_bool)
    end if
    call dgemm('N','N',nt,ncol,4*n,1._real64,moments,nt,fit,4*n,0._real64,val,nt)
    if (ikernel==11) call dgemm('N','N',nt,3,4*n,1._real64,chi,nt,fit(4*n*ncol+1),4*n,1._real64,val(1,13),nt)

    do j=1,m
      a=tnx(:,j)
      xc=tx(:,j)-c
      if (ikernel<=11) then
        u(:,j)=val(j,10:12)-xc(1)*val(j,1:3)-xc(2)*val(j,4:6)-xc(3)*val(j,7:9)+val(j,13:15)
        u(:,j)=merge(-u(:,j)/(4*pi),u(:,j)/(8*pi),ikernel==10)
        if (ikernel==11) cycle
      else
        u(:,j)=(a(1)*val(j,4:6)+a(2)*val(j,7:9)+a(3)*val(j,10:12)-merge(2,1,ikernel==13)*dot_product(a,xc)*val(j,1:3))/(4*pi)
      end if
      ! The edge terms, with r = y-x.
      do e=1,3
        do k=1,16
          r=sxbd(:,k,e)-tx(:,j)
          dy=dsxbd(:,k,e)
          f=fe(:3,k,e)
          rr=sqrt(sum(r*r))
          rxd=[r(2)*dy(3)-r(3)*dy(2),r(3)*dy(1)-r(1)*dy(3),r(1)*dy(2)-r(2)*dy(1)]
          if (ikernel==10) then
            line(:,j)=line(:,j)+dot_product(r,f)*w3t(k,e,j)/rr**3*rxd
            cycle
          end if
          nn=fe(4:6,k,e)
          ra=dot_product(r,a)
          if (ikernel==12) then
            line(:,j)=line(:,j)+ra*w3t(k,e,j)/rr**3*(((nn(2)*f(3)-nn(3)*f(2))*dy(1)+(nn(3)*f(1)-nn(1)*f(3))*dy(2) &
                +(nn(1)*f(2)-nn(2)*f(1))*dy(3))*r-dot_product(nn,f)*rxd)
            cycle
          end if
          g=fe(7:9,k,e)
          q=[dy(2)*f(3)-dy(3)*f(2),dy(3)*f(1)-dy(1)*f(3),dy(1)*f(2)-dy(2)*f(1)]
          wk=merge(w1(k,e,j),w3(k,e,j),swap(e,j))/rr**3
          line(:,j)=line(:,j)+(ra*q+dot_product(a,q)*r-dot_product(a,rxd)*f-dot_product(a,f)*rxd &
              -2*ra*(((nn(2)*g(3)-nn(3)*g(2))*dy(1)+(nn(3)*g(1)-nn(1)*g(3))*dy(2)+(nn(1)*g(2)-nn(2)*g(1))*dy(3))*r &
              -dot_product(nn,g)*rxd))*wk &
              -(6*ra*dot_product(f,rxd)*merge(w1(k,e,j),w5(k,e,j),swap(e,j))/rr**5)*r
        end do
      end do
      u(:,j)=u(:,j)+merge(1,-1,ikernel==13)*line(:,j)/(4*pi)
    end do
  end subroutine

  ! Orders 16 and 8: rows for the Koornwinder modes, the even ones first, become rows for the density at each node.
  subroutine modes_to_nodes(ref,nrow,rows)
    type(qa_tables), intent(in) :: ref
    integer, intent(in) :: nrow
    real(real64), intent(inout) :: rows(nrow,ref%nv)
    real(real64), allocatable :: half(:,:)
    integer :: j,neven,nodd
    neven=size(ref%koorn_u_even,1); nodd=size(ref%koorn_u_odd,1)
    allocate(half(nrow,ref%nv))
    if (ref%nv==136) then
      call dgemm('N','N',nrow,neven,neven,1._real64,rows,nrow,ref%koorn_u_even,neven,0._real64,half,nrow)
      call dgemm('N','N',nrow,nodd,nodd,1._real64,rows(1,neven+1),nrow,ref%koorn_u_odd,nodd,0._real64,half(1,neven+1),nrow)
    else
      call qa_gemm(nrow,neven,neven,rows,nrow,ref%koorn_u_even,neven,half,nrow)
      call qa_gemm(nrow,nodd,nodd,rows(:,neven+1:),nrow,ref%koorn_u_odd,nodd,half(:,neven+1:),nrow)
    end if
    do j=1,neven
      if (j>nodd) then
        rows(:,ref%koorn_pair_a(j))=half(:,j)
      else
        rows(:,ref%koorn_pair_a(j))=half(:,j)+half(:,neven+j)
        rows(:,ref%koorn_pair_b(j))=half(:,j)-half(:,neven+j)
      end if
    end do
  end subroutine

  ! The same for the matrix, from the fits of qa16_sto3d_build_fit_map_r64: u(:,:,j) are the 3 x 3 blocks of the 136 nodes at
  ! target j. With K e_b = Im(conj(M) C [0,e_b]) at node y, r = y-x and a = tnx,
  !   SLP    2 u = S I + grad S r^T
  !   DLP    -u = sym(K grad_s f r^T) + (scalar part of K) I + edges
  !   SLPn   u = K W[f] (a.r) + K (a.f n + n.f a - 2 (a.n)(n.f) n) + (a.K n) f + edges
  !   DLPn   u = 2 K W[g] (a.r) + K ((a.g - 4 (a.n)(n.g)) n + 2 (n.g) a) + (a.K n) g - a_m K grad_s f_m - e_i (a.K grad_s f_i) + edges
  ! before 1/(4 pi). The edges have 1/R^3, the DLPn's also 1/R^5, with the remainders at the root of
  ! qa16_sto3d_translate_edge_integrand_r64 where rfc is 4.
  subroutine qa16_sto3d_edge_translate_r64(ikernel,m,tx,tnx,sxbd,dsxbd,edge_basis,edge_values,ref,fit, &
       rfc,troot,correction,w1,w3,w5,omega,u)
    integer, intent(in) :: ikernel
    integer(int64), intent(in) :: m,rfc(3,m)
    real(real64), intent(in) :: tx(3,m),tnx(3,m),sxbd(3,16,3),dsxbd(3,16,3),edge_basis(48,edge_width),edge_values(48,value_width)
    type(qa_tables), intent(in) :: ref
    real(real64), intent(in), target :: fit(ref%nmap(ikernel))
    complex(real64), intent(in) :: troot(3,m),correction(2,3,m)
    real(real64), intent(in) :: w1(16,3,m),w3(16,3,m),w5(16,3,m),omega(m)
    real(real64), intent(out) :: u(3,3,nsource,m)
    integer, parameter :: n=nsource,nn=n*n,pair(8)=[1,2,3,4,2,4,1,3],ix(6)=[1,1,1,2,2,3],iy(6)=[1,2,3,2,3,3]
    real(real64), parameter :: pi=acos(-1._real64)
    real(real64), pointer, contiguous :: qp(:,:,:),sx(:,:),snx(:,:),g(:,:,:,:)
    real(real64), allocatable :: moments(:,:,:),chi(:,:,:),fields(:,:,:),K(:,:,:),H(:,:,:,:),op(:,:),rows(:,:),pot(:,:)
    real(real64), allocatable :: w3t(:,:,:),f0_weights(:,:,:,:),edge_f(:,:,:),hgrad(:,:,:),wg(:,:,:,:)
    complex(real64), allocatable :: root_ell(:,:,:),root_de(:,:,:),root_edge(:,:,:),root_f(:,:,:,:),root_fp(:,:,:,:)
    real(real64) :: lambda(16),dist2(16),r(3),dy(3),rxd(3),a(3),v(3),kn(3),ka(3),hm(3,3),b(3,3),r2,s3,s5,ra,q,f,s45,d45,s67,d67
    complex(real64) :: z,iz(16),ell(16),de(16),rz(3),dz(3),cz(3),proj(3),hz,moment,rp(3),dp(3),cp(3),hp,raz,eta,m5
    logical :: swap(3,m)
    integer(int64) :: j
    integer :: anchor,at,c,e,i,im,ip,l,nt,p,row

    nt=int(m)
    l=ref%nmap(ikernel)
    qp(1:n,1:n,1:8)=>fit(:8*nn); sx(1:3,1:n)=>fit(l-6*n+1:l-3*n); snx(1:3,1:n)=>fit(l-3*n+1:l)
    allocate(w3t(16,3,m),f0_weights(16,3,3,m),root_ell(16,3,m),root_edge(6,3,m))
    if (ikernel==13) allocate(root_de(16,3,m),root_f(3,3,3,m),root_fp(3,3,3,m))
    f0_weights=0; w3t=w3
    swap=rfc==4.and.aimag(troot)/=0
    lambda=sqrt((1-ref%tgl**2)*ref%wgl)*[((-1)**i,i=1,16)]
    do j=1,m
      a=0; if (ikernel>=12) a=tnx(:,j)
      do e=1,3
        if (rfc(e,j)==4.and.(swap(e,j).or.abs(real(troot(e,j),real64))>1)) w3t(:,e,j)=w1(:,e,j)
        if (.not.swap(e,j)) cycle
        z=troot(e,j)
        dist2=(real(z,real64)-ref%tgl)**2+aimag(z)**2
        iz=(conjg(z)-ref%tgl)/dist2
        ell=lambda*iz
        anchor=maxloc(real(ell)**2+aimag(ell)**2,dim=1)
        ell=ell/sum(ell)
        rz=0; dz=0; hz=0
        do i=1,16
          r=sxbd(:,i,e)-tx(:,j)
          rz=rz+ell(i)*r
          dz=dz+ell(i)*dsxbd(:,i,e)
          hz=hz+ell(i)*(sum(r*r)/dist2(i))
        end do
        ! Restore r(z).r(z)=0.
        r=real(rz,real64)-aimag(rz)*(sum(real(rz,real64)*aimag(rz))/sum(aimag(rz)**2))
        rz=cmplx(r*sqrt(sum(aimag(rz)**2)/max(sum(r*r),1.0e-32_real64*sum(aimag(rz)**2))),aimag(rz),real64)
        moment=correction(1,e,j)/(hz*sqrt(hz))/aimag(z)
        proj=rz*(sum(rz*dz)*moment)
        do i=1,3
          f0_weights(:,e,i,j)=aimag(ell*proj(i))
        end do
        if (ikernel==11) cycle
        root_ell(:,e,j)=ell
        cz=[rz(2)*dz(3)-rz(3)*dz(2),rz(3)*dz(1)-rz(1)*dz(3),rz(1)*dz(2)-rz(2)*dz(1)]
        if (ikernel==10) then
          root_edge(:,e,j)=0.5_real64*moment*(rz(ix)*cz(iy)+rz(iy)*cz(ix))
          cycle
        end if
        raz=sum(rz*a)
        root_edge(:,e,j)=raz*moment*[cz,-rz]
        if (ikernel==12) cycle
        ! The remainders of both powers as linear maps of f(z) and f'(z).
        de=ell*(sum(ell*iz)-iz)
        de(anchor)=0
        de(anchor)=-sum(de)
        rp=0; dp=0; hp=0
        do i=1,16
          rp=rp+de(i)*(sxbd(:,i,e)-sxbd(:,anchor,e))
          dp=dp+de(i)*(dsxbd(:,i,e)-dsxbd(:,anchor,e))
          hp=hp+de(i)*(sum((sxbd(:,i,e)-tx(:,j))**2)/dist2(i))
        end do
        cp=[rp(2)*dz(3)-rp(3)*dz(2),rp(3)*dz(1)-rp(1)*dz(3),rp(1)*dz(2)-rp(2)*dz(1)] &
            +[rz(2)*dp(3)-rz(3)*dp(2),rz(3)*dp(1)-rz(1)*dp(3),rz(1)*dp(2)-rz(2)*dp(1)]
        m5=-6/(hz*hz*sqrt(hz)*aimag(z))
        eta=correction(1,e,j)/cmplx(0,2*aimag(z),real64)
        proj=m5*((((correction(2,e,j)-aimag(eta)/aimag(z))-2.5_real64*eta*hp/hz)*raz+eta*sum(rp*a))*rz+eta*raz*rp)
        do i=1,3
          ip=mod(i,3)+1; im=mod(i+1,3)+1
          root_f(:,i,e,j)=proj*cz(i)+m5*eta*raz*cp(i)*rz+moment*((a(ip)*dz(im)-a(im)*dz(ip))*rz-a(i)*cz)
          root_f(ip,i,e,j)=root_f(ip,i,e,j)+moment*raz*dz(im)
          root_f(im,i,e,j)=root_f(im,i,e,j)-moment*raz*dz(ip)
          root_f(i,i,e,j)=root_f(i,i,e,j)-moment*sum(a*cz)
          root_fp(:,i,e,j)=m5*eta*raz*cz(i)*rz
        end do
        root_de(:,e,j)=de
      end do
    end do

    ! K(:,:,1) is the scalar part of conj(M) C at the nodes, K(:,:,2:4) the vector part.
    allocate(moments(m,n,4),fields(m,n,10),K(m,n,4))
    if (ikernel==11) then
      allocate(chi(m,n,4),pot(m,n))
      call qa16_lap3dslp_edge_translate_r64(m,tx,48_int64,sxbd,dsxbd,edge_basis,edge_values,w1,w3t,omega,moments,chi,f0_weights)
      call dgemm('N','N',nt,n,4*n,1._real64,chi,nt,fit(8*nn+1),4*n,0._real64,pot,nt)
      call dgemm('N','N',nt,n,4*n,1._real64,moments,nt,fit(12*nn+1),4*n,1._real64,pot,nt)
      call modes_to_nodes(ref,nt,pot)
    else
      call qa16_lap3ddlp_edge_translate_r64(m,tx,48_int64,sxbd,dsxbd,edge_basis,w1,w3t,omega,moments,f0_weights)
    end if
    do i=1,8,2
      call qa_pack_pair(nt,n,nt,nt,moments(:,:,pair(i)),moments(:,:,pair(i+1)),fields(:,:,9),fields(:,:,10))
      call dgemm('N','N',nt,n,n,1._real64,fields(1,1,9),nt,qp(:,:,i),n,0._real64,fields(1,1,i),nt)
      call dgemm('N','N',nt,n,n,1._real64,fields(1,1,10),nt,qp(:,:,i+1),n,0._real64,fields(1,1,i+1),nt)
    end do
    do p=1,n
      do j=1,m
        s45=0.5_real64*(fields(j,p,5)+fields(j,p,6)); d45=0.5_real64*(fields(j,p,5)-fields(j,p,6))
        s67=0.5_real64*(fields(j,p,7)+fields(j,p,8)); d67=0.5_real64*(fields(j,p,7)-fields(j,p,8))
        K(j,p,1)=fields(j,p,4)+s45+s67
        K(j,p,2)=fields(j,p,2)+s45-s67
        K(j,p,3)=fields(j,p,1)-d45-d67
        K(j,p,4)=fields(j,p,3)-d45+d67
      end do
    end do
    do i=1,4
      call modes_to_nodes(ref,nt,K(1,1,i))
    end do
    if (ikernel==11) then
      do j=1,m
        do p=1,n
          do i=1,3
            u(:,i,p,j)=K(j,p,2:4)*(sx(i,p)-tx(i,j))/(8*pi)
            u(i,i,p,j)=u(i,i,p,j)+pot(j,p)/(8*pi)
          end do
        end do
      end do
      return
    end if
    deallocate(moments,fields)

    if (ikernel==10) then
      ! xx, xy, xz, yy, yz, zz of the symmetric part.
      allocate(H(6,m,3,n),rows(6*nt,n),op(6*nt,16))
      do p=1,n
        do j=1,m
          v=K(j,p,2:4); r=sx(:,p)-tx(:,j)
          hm=reshape([K(j,p,1),v(3),-v(2), -v(3),K(j,p,1),v(1), v(2),-v(1),K(j,p,1)],[3,3])
          do i=1,3
            H(:,j,i,p)=0.5_real64*(hm(ix,i)*r(iy)+hm(iy,i)*r(ix))
          end do
        end do
      end do
      call dgemm('N','N',6*nt,n,3*n,1._real64,H,6*nt,fit(8*nn+1),3*n,0._real64,rows,6*nt)
      do e=1,3
        do i=1,16
          dy=dsxbd(:,i,e)
          do j=1,m
            r=sxbd(:,i,e)-tx(:,j)
            rxd=[r(2)*dy(3)-r(3)*dy(2),r(3)*dy(1)-r(1)*dy(3),r(1)*dy(2)-r(2)*dy(1)]*(w3t(i,e,j)/sqrt(sum(r*r))**3)
            row=6*int(j)-6
            op(row+1:row+6,i)=0.5_real64*(r(ix)*rxd(iy)+r(iy)*rxd(ix))
            if (swap(e,j)) op(row+1:row+6,i)=op(row+1:row+6,i)+aimag(root_ell(i,e,j)*root_edge(:,e,j))
          end do
        end do
        call dgemm('N','N',6*nt,n,16,1._real64,op,6*nt,fit(11*nn+16*(e-1)+1),48,1._real64,rows,6*nt)
      end do
      call modes_to_nodes(ref,6*nt,rows)
      do j=1,m
        do p=1,n
          do c=1,6
            f=-rows(6*(j-1)+c,p)/(4*pi)
            if (ix(c)==iy(c)) f=f-K(j,p,1)/(4*pi)
            u(ix(c),iy(c),p,j)=f; u(iy(c),ix(c),p,j)=f
          end do
        end do
      end do
      return
    end if

    ! The tractions: rows(:,:) are blocks (3,m) for each direction of each mode, or for the DLPn of each node.
    allocate(H(3,m,3,n),rows(9*nt,n),op(3*nt,32))
    if (ikernel==13) then
      g(1:3,1:n,1:3,1:n)=>fit(17*nn+1:26*nn)
      at=26*nn+288*n                                         ! grad_s f, and 3*nn later f on the edges
      allocate(hgrad(3,m,n),wg(3,m,3,n),edge_f(3*nt,16,3))
    end if
    do p=1,n
      do j=1,m
        v=K(j,p,2:4)
        H(:,j,1,p)=[K(j,p,1),v(3),-v(2)]; H(:,j,2,p)=[-v(3),K(j,p,1),v(1)]; H(:,j,3,p)=[v(2),-v(1),K(j,p,1)]
      end do
    end do
    if (ikernel==13) call dgemm('N','N',3*nt,n,3*n,1._real64,H,3*nt,fit(at+1),3*n,0._real64,hgrad,3*nt)
    do p=1,n
      do j=1,m
        a=tnx(:,j)
        if (ikernel==13) then
          kn=matmul(H(:,j,:,p),snx(:,p)); ka=2*matmul(H(:,j,:,p),a)
          do i=1,3
            wg(:,j,i,p)=kn*(a(i)-4*dot_product(a,snx(:,p))*snx(i,p))+ka*snx(i,p)
            wg(i,j,i,p)=wg(i,j,i,p)+dot_product(a,kn)
          end do
        end if
        H(:,j,:,p)=(merge(2,1,ikernel==13)*dot_product(a,sx(:,p)-tx(:,j)))*H(:,j,:,p)
      end do
    end do
    call dgemm('N','N',3*nt,3*n,3*n,1._real64,H,3*nt,fit(8*nn+1),3*n,0._real64,rows,3*nt)
    if (ikernel==13) call dgemm('N','N',3*nt,3*n,3*n,1._real64,wg,3*nt,g,3*n,1._real64,rows,3*nt)
    do e=1,3
      do i=1,16
        dy=dsxbd(:,i,e)
        do j=1,m
          a=tnx(:,j)
          r=sxbd(:,i,e)-tx(:,j)
          r2=sum(r*r)
          ra=dot_product(r,a)
          rxd=[r(2)*dy(3)-r(3)*dy(2),r(3)*dy(1)-r(1)*dy(3),r(1)*dy(2)-r(2)*dy(1)]
          row=3*int(j)-3
          s3=merge(w1(i,e,j),merge(w3t(i,e,j),w3(i,e,j),ikernel==12),swap(e,j))/(r2*sqrt(r2))
          f=merge(2,1,ikernel==13)*ra*s3
          op(row+1:row+3,2*i-1)=f*rxd; op(row+1:row+3,2*i)=-f*r
          if (swap(e,j)) then
            f=merge(2,1,ikernel==13)
            op(row+1:row+3,2*i-1)=op(row+1:row+3,2*i-1)+f*aimag(root_ell(i,e,j)*root_edge(:3,e,j))
            op(row+1:row+3,2*i)=op(row+1:row+3,2*i)+f*aimag(root_ell(i,e,j)*root_edge(4:,e,j))
          end if
          if (ikernel==12) cycle
          s5=-6*merge(w1(i,e,j),w5(i,e,j),swap(e,j))/(r2*r2*sqrt(r2))
          q=dot_product(a,rxd)
          do l=1,3
            ip=mod(l,3)+1; im=mod(l+1,3)+1
            v=(s3*(a(ip)*dy(im)-a(im)*dy(ip))+s5*ra*rxd(l))*r-s3*a(l)*rxd
            v(ip)=v(ip)+s3*ra*dy(im)
            v(im)=v(im)-s3*ra*dy(ip)
            v(l)=v(l)-s3*q
            if (swap(e,j)) v=v+aimag(root_ell(i,e,j)*root_f(:,l,e,j)+root_de(i,e,j)*root_fp(:,l,e,j))
            edge_f(row+1:row+3,i,l)=v
          end do
        end do
      end do
      call dgemm('N','N',3*nt,3*n,32,1._real64,op,3*nt,fit(merge(17,26,ikernel==12)*nn+32*(e-1)+1),96,1._real64,rows,3*nt)
      if (ikernel==12) cycle
      do l=1,3
        call dgemm('N','N',3*nt,n,16,1._real64,edge_f(1,1,l),3*nt,fit(at+3*nn+16*(e-1)+1),48,1._real64,rows(3*nt*(l-1)+1,1),9*nt)
      end do
    end do
    if (ikernel==12) call modes_to_nodes(ref,9*nt,rows)
    do j=1,m
      a=tnx(:,j)
      do p=1,n
        do i=1,3
          row=3*((i-1)*nt+int(j)-1)
          b(:,i)=rows(row+1:row+3,p)
        end do
        if (ikernel==13) then
          v=hgrad(:,j,p)
          do i=1,3
            b(:,i)=b(:,i)-a(i)*v
            b(i,i)=b(i,i)-dot_product(a,v)
          end do
        else
          v=K(j,p,2:4)
          kn=K(j,p,1)*snx(:,p)+[v(2)*snx(3,p)-v(3)*snx(2,p),v(3)*snx(1,p)-v(1)*snx(3,p),v(1)*snx(2,p)-v(2)*snx(1,p)]
          ka=K(j,p,1)*a+[v(2)*a(3)-v(3)*a(2),v(3)*a(1)-v(1)*a(3),v(1)*a(2)-v(2)*a(1)]
          do i=1,3
            b(:,i)=b(:,i)+kn*(a(i)-2*dot_product(a,snx(:,p))*snx(i,p))+ka*snx(i,p)
            b(i,i)=b(i,i)+dot_product(a,kn)
          end do
        end if
        u(:,:,p,j)=b/(4*pi)
      end do
    end do
  end subroutine

  ! Step 7 of the matrix: the same as rows. Column k of near is target k's block, its components for one density after the other,
  ! which are 1 at one node, and for Stokes in one direction.
  subroutine qa_edge_translate_r64(ikernel,ref,device,npatches,local_start,m,tx,group,frame,qhat,nr,edge,deriv,nin, &
      fit,rfc,troot,weff1,weff3,weff5,correction,nmoment,moments,omega,nc,near,info,tnx,nclose,near_ids,tswap,wswap)
    integer, intent(in) :: ikernel
    type(qa_tables), intent(in) :: ref
    integer, intent(in) :: device,npatches
    integer(int64), intent(in) :: local_start(npatches+1),m   ! targets local_start(p) to local_start(p+1)-1 of patch p
    real(real64), intent(in) :: tx(3,m)
    integer, intent(in) :: group(m)                          ! 3 near the patch, 4 on it, the others are done
    real(real64), intent(in) :: frame(13,npatches),qhat(3,npatches)
    integer, intent(in) :: nr
    real(real64), intent(in) :: edge(3,nr,3,npatches),deriv(3,nr,3,npatches)
    integer, intent(in) :: nin
    real(real64), intent(in) :: fit(ref%nmap(ikernel),npatches)
    integer(int64), intent(in) :: rfc(3,m)
    complex(real64), intent(in) :: troot(3,m)
    real(real64), intent(in) :: weff1(ref%ng,3,m),weff3(ref%ng,3,m),weff5(ref%ng,3,m)
    complex(real64), intent(in) :: correction(ref%ncorr,3,m)
    integer, intent(in) :: nmoment
    real(real64), intent(in) :: moments(nmoment,3,m),omega(m)
    integer, intent(in) :: nc
    real(real64), intent(inout) :: near(nc*ref%nd(ikernel)*ref%nv,m)
    integer, intent(inout) :: info
    integer(int64), optional, intent(inout) :: nclose(npatches),near_ids(m)
    complex(real64), optional, intent(in) :: tswap(3,m)
    real(real64), optional, intent(in) :: wswap(8,3,m)
    real(real64), intent(in), optional :: tnx(3,m)
    call qa_translate_edge_integrand_r64(ikernel,ref,device,npatches,local_start,m,tx,group,frame,qhat,nr,edge,deriv, &
         ref%nd(ikernel),ref%nd(ikernel)*ref%nv,fit,rfc,troot,weff1,weff3,weff5,correction,nmoment,moments,omega,nc,near,info,tnx, &
         map=.true.,nclose=nclose,near_ids=near_ids,tswap=tswap,wswap=wswap)
  end subroutine
end module
