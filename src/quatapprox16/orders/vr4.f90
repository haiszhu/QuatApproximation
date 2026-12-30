! Order 4: the tables and polynomial steps of its fits and edge integrals. The routines that use them are in quatapprox.f90.

! c(ldc,n) = a(lda,k) b(ldb,n) for the small products of order 4, n = 4 or 6 and k <= 64. In the platform's folder, fit_vr4.c.
module qa4_gemm_mod
  implicit none
  interface
    subroutine qa4_gemm_r64(m,n,k,a,lda,b,ldb,c,ldc) bind(C)
      use iso_c_binding, only: c_int64_t, c_double
      integer(c_int64_t), value :: m,n,k,lda,ldb,ldc
      real(c_double), intent(in) :: a(*),b(ldb,*)       ! a(lda,k)
      real(c_double), intent(inout) :: c(ldc,*)
    end subroutine
  end interface
end module

! The kernels of order 4 in the platform's folder, fit_vr4.c and edges_vr4.c, with the same names and arguments on every platform.
! Each returns 0 when it did the work. Any other value leaves it to the plain code in quatapprox.f90, as for a zero or nonfinite
! pivot, or for a number of densities nc that the kernel does not take.
module qa4_kernels_mod
  use, intrinsic :: iso_c_binding, only: c_int, c_int32_t, c_int64_t, c_double, c_double_complex
  implicit none
  public

  interface
    ! qa_lap3ddlp_build_matrix_r64 and the fit in one call, without md, from the nodes sx(3,10) and qa4_lap3d_mod's
    ! md_poly(20,3,10), for sigma(10): a(4,10).
    integer(c_int) function qa4_lap3ddlp_build_fit(sx,md_poly,sigma,a) bind(C)
      import :: c_int, c_double
      real(c_double), intent(in) :: sx(*), md_poly(*), sigma(*)
      real(c_double), intent(inout) :: a(*)
    end function
    ! The fits to the unit scalar density at each node, map(4,10,10).
    integer(c_int) function qa4_lap3ddlp_build_fit_map(sx,md_poly,map) bind(C)
      import :: c_int, c_double
      real(c_double), intent(in) :: sx(*), md_poly(*)
      real(c_double), intent(inout) :: map(*)
    end function
    ! The SLPn's fit of one vector density f(3,10): a(4,10).
    integer(c_int) function qa4_lap3dslpn_build_fit(sx,md_poly,nc,f,a) bind(C)
      import :: c_int, c_int32_t, c_double
      integer(c_int32_t), value :: nc
      real(c_double), intent(in) :: sx(*), md_poly(*), f(*)
      real(c_double), intent(inout) :: a(*)
    end function
    ! The harmonic fit of the SLP, DLPn and DLPnn, rhs(25,nc) to c(25,nc), nc = 1 or 10.
    integer(c_int) function qa4_lap3d_build_fit(sx,snx,sxbd,nc,rhs,c) bind(C)
      import :: c_int, c_int32_t, c_double
      integer(c_int32_t), value :: nc
      real(c_double), intent(in) :: sx(*), snx(*), sxbd(*), rhs(*)
      real(c_double), intent(inout) :: c(*)
    end function
    ! The edge integrals of the DLP, SLPn, SLP, DLPn and DLPnn for nc = 1 or 10 densities.
    integer(c_int) function qa4_lap3ddlp_translate_edge_integrand(m,tx,sxbd,dsxbd,nc,a, &
         harmonic_index,harmonic_value,adjoint_first, &
         adjoint_term,adjoint_value,tgl,w1,omega,moments,pot) bind(C)
      import :: c_int, c_int32_t, c_int64_t, c_double
      integer(c_int64_t), value :: m
      integer(c_int32_t), value :: nc
      real(c_double), intent(in) :: tx(*), sxbd(*), dsxbd(*), tgl(*), w1(*), omega(*)
      integer(c_int32_t), intent(in) :: harmonic_index(*), adjoint_first(*), adjoint_term(*)
      real(c_double), intent(in) :: harmonic_value(*), adjoint_value(*)
      real(c_double), intent(in) :: a(*)
      real(c_double), intent(in), optional :: moments(*)
      real(c_double), intent(inout) :: pot(*)
    end function
    integer(c_int) function qa4_lap3dslpn_translate_edge_integrand(m,tx,sxbd,dsxbd,nc,a, &
         harmonic_index,harmonic_value,adjoint_first, &
         adjoint_term,adjoint_value,tgl,w1,omega,moments,grad) bind(C)
      import :: c_int, c_int32_t, c_int64_t, c_double
      integer(c_int64_t), value :: m
      integer(c_int32_t), value :: nc
      real(c_double), intent(in) :: tx(*), sxbd(*), dsxbd(*), tgl(*), w1(*), omega(*)
      integer(c_int32_t), intent(in) :: harmonic_index(*), adjoint_first(*), adjoint_term(*)
      real(c_double), intent(in) :: harmonic_value(*), adjoint_value(*)
      real(c_double), intent(in) :: a(*)
      real(c_double), intent(in), optional :: moments(*)
      real(c_double), intent(inout) :: grad(*)
    end function
    integer(c_int) function qa4_lap3dslp_translate_edge_integrand(m,tx,sxbd,dsxbd,nc,c,tgl,w1,omega,nm,moments,pot) bind(C)
      import :: c_int, c_int32_t, c_int64_t, c_double
      integer(c_int64_t), value :: m
      integer(c_int32_t), value :: nc
      real(c_double), intent(in) :: tx(*), sxbd(*), dsxbd(*), tgl(*), w1(*), omega(*)
      integer(c_int64_t), value :: nm
      real(c_double), intent(in) :: c(*)
      real(c_double), intent(in), optional :: moments(*)
      real(c_double), intent(inout) :: pot(*)
    end function
    integer(c_int) function qa4_lap3ddlpn_translate_edge_integrand(m,tx,sxbd,dsxbd,nc,c, &
         tgl,rfc,troot,correction,w1,omega,moments,grad) bind(C)
      import :: c_int, c_int32_t, c_int64_t, c_double_complex, c_double
      integer(c_int64_t), value :: m
      integer(c_int32_t), value :: nc
      real(c_double), intent(in) :: tx(*), sxbd(*), dsxbd(*), tgl(*), w1(*), omega(*)
      integer(c_int64_t), intent(in), optional :: rfc(*)
      complex(c_double_complex), intent(in), optional :: troot(*), correction(*)
      real(c_double), intent(in) :: c(*)
      real(c_double), intent(in), optional :: moments(*)
      real(c_double), intent(inout) :: grad(*)
    end function
    integer(c_int) function qa4_lap3ddlpnn_translate_edge_integrand(m,tx,sxbd,dsxbd,nc,c, &
         tgl,rfc,troot,correction,w1,omega,moments,hess) bind(C)
      import :: c_int, c_int32_t, c_int64_t, c_double_complex, c_double
      integer(c_int64_t), value :: m
      integer(c_int32_t), value :: nc
      real(c_double), intent(in) :: tx(*), sxbd(*), dsxbd(*), tgl(*), w1(*), omega(*)
      integer(c_int64_t), intent(in) :: rfc(*)
      complex(c_double_complex), intent(in) :: troot(*), correction(*)
      real(c_double), intent(in) :: c(*)
      real(c_double), intent(in), optional :: moments(*)
      real(c_double), intent(inout) :: hess(*)
    end function
    ! The Stokes fit of one density, its edge integrals, and the blocks u(3,3,10,m) of the ten unit densities.
    integer(c_int) function qa4_sto3d_build_fit(ikernel,sx,snx,rts,rps,sxbd,dsxbd,du,dv,edge_p,nc,f,c,e,v) bind(C)
      import :: c_int, c_int32_t, c_double
      integer(c_int32_t), value :: ikernel, nc
      real(c_double), intent(in) :: sx(*), snx(*), rts(*), rps(*), sxbd(*), dsxbd(*), du(*), dv(*), edge_p(*), f(*)
      real(c_double), intent(inout) :: c(*), e(*), v(*)
    end function
    integer(c_int) function qa4_sto3d_translate_edge_integrand(ikernel,m,tx,tnx,sxbd,dsxbd,nc,c,e,v,tgl,rfc,troot,correction,w1, &
         omega,moments,u) bind(C)
      import :: c_int, c_int32_t, c_int64_t, c_double_complex, c_double
      integer(c_int32_t), value :: ikernel, nc
      integer(c_int64_t), value :: m
      integer(c_int64_t), intent(in) :: rfc(*)
      real(c_double), intent(in) :: tx(*), tnx(*), sxbd(*), dsxbd(*), c(*), e(*), v(*), tgl(*), w1(*), omega(*)
      complex(c_double_complex), intent(in) :: troot(*), correction(*)
      real(c_double), intent(in), optional :: moments(*)
      real(c_double), intent(inout) :: u(*)
    end function
    integer(c_int) function qa4_sto3d_edge_translate(ikernel,m,tx,tnx,sx,snx,rts,rps,sxbd,dsxbd,du,dv,edge_p,tgl,rfc,troot, &
         correction,w1,omega,moments,u) bind(C)
      import :: c_int, c_int32_t, c_int64_t, c_double_complex, c_double
      integer(c_int32_t), value :: ikernel
      integer(c_int64_t), value :: m
      integer(c_int64_t), intent(in) :: rfc(*)
      real(c_double), intent(in) :: tx(*), tnx(*), sx(*), snx(*), rts(*), rps(*), sxbd(*), dsxbd(*), du(*), dv(*)
      real(c_double), intent(in) :: edge_p(*), tgl(*), w1(*), omega(*)
      complex(c_double_complex), intent(in) :: troot(*), correction(*)
      real(c_double), intent(in), optional :: moments(*)
      real(c_double), intent(inout) :: u(*)
    end function
  end interface
end module

! ======== Laplace ========

! 10 VR4 nodes, harmonics of degrees 1:4 and 15 translated rows per quaternion component, with order 16's
! conventions and row and column order.
module qa4_lap3d_mod
  use, intrinsic :: iso_fortran_env, only: real64, int32, int64
  implicit none
  public

  integer, parameter :: nterms=4, nsource=10, nfit=4*nsource, ncoeff=15
  integer, parameter :: nhigher=ncoeff-3
  ! The harmonic basis of the SLP, DLPn and DLPnn: extensions of x^i y^j from
  ! z=0 with zero slope (degree 0:4, terms 1:15), then with zero value and
  ! slope x^i y^j (degree 0:3, terms 16:25). Term (i+j)(i+j+1)/2+j+1 of each.
  integer, parameter :: nbasis=25, neven=15
  ! Nodes per edge of the SSQ weights: GL8.
  integer, parameter :: nedge=8
  ! The edge nodes that complete the fit's ten node values.
  integer, parameter :: qa4_lap3d_fit_nodes(5)=[1,2,3,4,12]
  ! Moments of 1/R^3 and 1/R^5 on the edges' uniform levels, and GL nodes for them.
  integer, parameter :: npanel=6
  real(real64), parameter :: half_sqrt2=sqrt(2.0_real64)/2.0_real64
  complex(real64), parameter :: zero=(0.0_real64,0.0_real64), one=(1.0_real64,0.0_real64)
  complex(real64), parameter :: linear_basis(3,2)=reshape([ &
       zero,cmplx(-half_sqrt2,0.0_real64,real64),cmplx(0.0_real64,half_sqrt2,real64),one,zero,zero],[3,2])
  ! coeff(2:4,:)=-coeff(2:4,:) in the translations.
  real(real64), parameter :: component_sign(4)=[1.0_real64,-1.0_real64,-1.0_real64,-1.0_real64]

  ! The recurrence and LocLoc tables depend on the order only.
  logical, save :: have_tables=.false.
  real(real64), save :: legendre_first(0:nterms,0:nterms), legendre_second(0:nterms,0:nterms)
  real(real64), save :: factors(ncoeff,nsource,2)
  ! Monomials t^beta of degree 0:3 in the global axes, by degree, first:
  ! 1, x, y, z, xx, xy, xz, yy, yz, zz, xxx, xxy, xxz, xyy, xyz, xzz, yyy,
  ! yyz, yzz, zzz. monomial_first(d) is the first of degree d.
  integer, parameter :: nmono=20, nquad_mono=10
  integer, parameter :: monomial_first(0:nterms)=[1,2,5,11,21]
  ! The harmonics of -t of degree 0:3 and order 0:degree as polynomials in
  ! t: coefficient of monomial beta in Re and Im.
  real(real64), save :: harmonic_poly_real(nmono,0:nterms-1,0:nterms-1)
  real(real64), save :: harmonic_poly_imag(nmono,0:nterms-1,0:nterms-1)
  ! The gradients of the edge harmonics, fbd's rows 4:15 of degree 2:4, as
  ! polynomials in x: coefficient of monomial alpha in component g.
  real(real64), save :: gradient_poly_real(nmono,3,4:ncoeff), gradient_poly_imag(nmono,3,4:ncoeff)
  integer, parameter :: row_degree(ncoeff)=[0,1,1,2,2,2,3,3,3,3,4,4,4,4,4]
  ! The field at an edge node x for a target t is sum field(e) x^alpha t^beta
  ! over the entries e: alpha of degree >= 1, beta of degree <= 2, total
  ! degree n-1 for the sources of degree n. field_map(e,jj) gives field(e)
  ! from a(:,col) of degree n, jj running over a's entries of that degree
  ! as stored. linear_map(e,jj) likewise gives the w1 field (components 1:3)
  ! and the Asvestas term (4) at monomial t^beta of degree n-1.
  integer, parameter :: nfield=192, nlinear=4*nmono
  integer, save :: field_alpha(nfield), field_beta(nfield), field_component(nfield)
  integer, save :: field_first(nterms+1), linear_first(nterms+1)
  real(real64), save :: field_map(nfield,4*nterms), linear_map(nlinear,4*nterms)
  ! The nonzero entries of field_map and linear_map by row, at most four,
  ! in the order of jj, with the place of the entry in a(4,nsource); zeros
  ! at a(1,1) fill a row. 768 and 320 products instead of the full blocks'
  ! 2824 and 1040.
  integer, parameter :: row_nonzero=4
  integer, save :: field_index(row_nonzero,nfield), linear_index(row_nonzero,nlinear)
  real(real64), save :: field_value(row_nonzero,nfield), linear_value(row_nonzero,nlinear)
  ! The same maps by entry of a, for the rows of quaternion_rows. The
  ! field is harmonic in the edge point and in the target, so its monomials
  ! with z to the power 0 or 1 fix it: each stands for the harmonic xi that
  ! completes it, xi(1:16) = 1, x, y, z, xx-zz, xy, xz, yy-zz, yz, xxx-3xzz,
  ! xxy-yzz, xxz-zzz/3, xyy-xzz, xyz, yyy-3yzz, yyz-zzz/3. Terms 1:162 are
  ! the field's xi_alpha(s)*xi_beta(t) by beta, alpha, component (alpha of
  ! degree 1:3, 1:2 and 1 for beta of degree 0, 1 and 2), terms 163:226 the
  ! linear terms by beta, component. Entry (c,k) of a has the products
  ! adjoint_first(i):adjoint_first(i+1)-1, i=4*(k-1)+c.
  integer, parameter :: nharmonic=16, nadjoint=455, nadjoint_field=162
  integer, save :: adjoint_first(nfit+1), adjoint_term(nadjoint)
  real(real64), save :: adjoint_value(nadjoint)
  ! G=tau.L+r.F' is harmonic in the target, so 12 terms in t give it. The
  ! table takes a to its coefficients by row, as field_index does: the field
  ! at s on the harmonics that x, y, z, xx, xy, xz, yy, yz, xxx, xxy, xxz,
  ! xyy, xyz, yyy, yyz start (3 components each), then L at the origin and
  ! the Asvestas term's value and derivatives there of order 1:3.
  integer, parameter :: nharmonic_row=64
  integer, save :: harmonic_index(row_nonzero,nharmonic_row)
  real(real64), save :: harmonic_value(row_nonzero,nharmonic_row)
  ! MD's entries Im(d R_l^p/dx_c) for l=1:4, p=1:l (column k=l(l-1)/2+p) as
  ! polynomials in x: coefficient of monomial alpha of degree l-1.
  real(real64), save :: md_poly(nmono,3,nterms*(nterms+1)/2)

contains

  ! The rows from the weights w1 of 1/R at the edge nodes and the solid angle.
  subroutine quaternion_rows(m, tx, sxbd, dsxbd, w1, omega, rows)
    integer, parameter :: nb=12
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(3,m), sxbd(3,nb), dsxbd(3,nb), w1(nb,m), omega(m)
    real(real64), intent(out) :: rows(m,nsource,4)
    real(real64) :: slope(nharmonic,nb), xi(nharmonic), unused(nharmonic), tau(4), sums(3,nharmonic)
    real(real64) :: term(nadjoint_field+4*nharmonic), value
    integer(int64) :: j
    integer :: i, k, b, c, at, last

    do i=1,nb
      call harmonics(sxbd(:,i),dsxbd(:,i),unused,slope(:,i))
    end do
    do j=1,m
      call harmonics(tx(:,j),tx(:,j),xi,unused)
      sums=0
      tau=[0.0_real64,0.0_real64,0.0_real64,omega(j)]
      do i=1,nb
        tau(:3)=tau(:3)+w1(i,j)*dsxbd(:,i)
        do k=2,nharmonic
          sums(:,k)=sums(:,k)+(w1(i,j)*(sxbd(:,i)-tx(:,j)))*slope(k,i)
        end do
      end do
      at=0
      do b=1,9
        last=4
        if (b <= 4) last=9
        if (b == 1) last=nharmonic
        do k=2,last
          term(at+1:at+3)=sums(:,k)*xi(b)
          at=at+3
        end do
      end do
      do b=1,nharmonic
        term(at+1:at+4)=tau*xi(b)
        at=at+4
      end do
      do k=1,nsource
        do c=1,4
          i=4*(k-1)+c
          value=0
          do at=adjoint_first(i),adjoint_first(i+1)-1
            value=value+adjoint_value(at)*term(adjoint_term(at))
          end do
          rows(j,k,c)=value
        end do
      end do
    end do

  contains
    ! The harmonics xi at p and their slopes along d.
    subroutine harmonics(p, d, h, dh)
      real(real64), intent(in) :: p(3), d(3)
      real(real64), intent(out) :: h(nharmonic), dh(nharmonic)
      real(real64) :: x, y, z, xx, yy
      x=p(1)
      y=p(2)
      z=p(3)
      xx=x*x-z*z
      yy=y*y-z*z
      h=[1.0_real64,x,y,z,xx,x*y,x*z,yy,y*z,x*(xx-2*z*z),xx*y,z*(xx+2*z*z/3),x*yy,x*y*z,y*(yy-2*z*z),z*(yy+2*z*z/3)]
      dh=[0.0_real64,d(1),d(2),d(3),2*(x*d(1)-z*d(3)),x*d(2)+y*d(1),x*d(3)+z*d(1),2*(y*d(2)-z*d(3)),y*d(3)+z*d(2), &
           3*xx*d(1)-6*x*z*d(3),2*x*y*d(1)+xx*d(2)-2*y*z*d(3),2*x*z*d(1)+xx*d(3),yy*d(1)+2*x*y*d(2)-2*x*z*d(3), &
           y*z*d(1)+x*z*d(2)+x*y*d(3),3*yy*d(2)-6*y*z*d(3),2*y*z*d(2)+yy*d(3)]
    end subroutine
  end subroutine

  ! Row of the monomial x^i y^j.
  pure integer function term(i, j)
    integer, intent(in) :: i, j
    term=(i+j)*(i+j+1)/2+j+1
  end function

  ! The basis at x.
  subroutine harmonic_basis(x, h)
    real(real64), intent(in) :: x(3)
    real(real64), intent(out) :: h(nbasis)
    real(real64) :: px(-4:4), py(-4:4), z, lap
    integer :: i, j, d

    z=x(3)
    px=0; py=0
    do i=0,4
      px(i)=x(1)**i; py(i)=x(2)**i
    end do
    do d=0,4
      do j=0,d
        i=d-j
        lap=i*(i-1)*px(i-2)*py(j)+j*(j-1)*px(i)*py(j-2)
        h(term(i,j))=px(i)*py(j)-z**2/2*lap
        if (d==4) h(term(i,j))=h(term(i,j))+z**4/24*(i*(i-1)*(i-2)*(i-3)*px(i-4)*py(j) &
             +2*i*(i-1)*j*(j-1)*px(i-2)*py(j-2)+j*(j-1)*(j-2)*(j-3)*px(i)*py(j-4))
        if (d<4) h(neven+term(i,j))=z*px(i)*py(j)-z**3/6*lap
      end do
    end do
  end subroutine

  ! The derivatives along d of the basis, from its values h.
  subroutine harmonic_slopes(h, d, dh)
    real(real64), intent(in) :: h(nbasis), d(3)
    real(real64), intent(out) :: dh(nbasis)
    integer :: i, j, k

    dh=0
    do k=0,4
      do j=0,k
        i=k-j
        if (i>0) dh(term(i,j))=dh(term(i,j))+d(1)*i*h(term(i-1,j))
        if (j>0) dh(term(i,j))=dh(term(i,j))+d(2)*j*h(term(i,j-1))
        if (i>1) dh(term(i,j))=dh(term(i,j))-d(3)*i*(i-1)*h(neven+term(i-2,j))
        if (j>1) dh(term(i,j))=dh(term(i,j))-d(3)*j*(j-1)*h(neven+term(i,j-2))
        if (k==4) cycle
        dh(neven+term(i,j))=d(3)*h(term(i,j))
        if (i>0) dh(neven+term(i,j))=dh(neven+term(i,j))+d(1)*i*h(neven+term(i-1,j))
        if (j>0) dh(neven+term(i,j))=dh(neven+term(i,j))+d(2)*j*h(neven+term(i,j-1))
      end do
    end do
  end subroutine

  ! The coefficients of the derivatives in x, y, z of the functions c.
  subroutine harmonic_gradient(nc, c, dc)
    integer, intent(in) :: nc
    real(real64), intent(in) :: c(nbasis,nc)
    real(real64), intent(out) :: dc(nbasis,nc,3)
    integer :: i, j, k

    dc=0
    do k=0,3
      do j=0,k
        i=k-j
        dc(term(i,j),:,1)=(i+1)*c(term(i+1,j),:)
        dc(term(i,j),:,2)=(j+1)*c(term(i,j+1),:)
        dc(term(i,j),:,3)=c(neven+term(i,j),:)
        if (k==3) cycle
        dc(neven+term(i,j),:,1)=(i+1)*c(neven+term(i+1,j),:)
        dc(neven+term(i,j),:,2)=(j+1)*c(neven+term(i,j+1),:)
        dc(neven+term(i,j),:,3)=-(i+2)*(i+1)*c(term(i+2,j),:)-(j+2)*(j+1)*c(term(i,j+2),:)
      end do
    end do
  end subroutine

  ! J of the basis at t from the 1/R weights w1 at the edge nodes and omega:
  ! about t the function h of degree k gives -oint (r x tau).grad h/(k R),
  ! and a shift by -t returns to the frame's origin.
  subroutine harmonic_rows(t, sxbd, dsxbd, w1, omega, row)
    real(real64), intent(in) :: t(3), sxbd(3,12), dsxbd(3,12), w1(12), omega
    real(real64), intent(out) :: row(nbasis)
    real(real64) :: h(nbasis), dh(nbasis), r(3), even(neven), odd(neven), lap(neven), lap2(neven), lapo(neven)
    integer :: i, j, k, a, family

    row=0
    do i=1,12
      r=sxbd(:,i)-t
      call harmonic_basis(r,h)
      call harmonic_slopes(h,cross(dsxbd(:,i),r),dh)
      row=row+w1(i)*dh
    end do
    do k=0,4
      do j=0,k
        if (k>0) row(term(k-j,j))=row(term(k-j,j))/k
        if (k<4) row(neven+term(k-j,j))=row(neven+term(k-j,j))/(k+1)
      end do
    end do
    row(1)=-omega

    ! In z, then in x and y by Horner's rule run backward.
    even=row(:neven)
    odd=0
    odd(:nbasis-neven)=row(neven+1:)
    call laplacian(even,lap)
    call laplacian(lap,lap2)
    call laplacian(odd,lapo)
    row(:neven)=even-t(3)**2/2*lap+t(3)**4/24*lap2-t(3)*lapo
    call laplacian(lapo,lap2)
    row(:neven)=row(:neven)+t(3)**3/6*lap2
    odd=odd-t(3)**2/2*lapo+t(3)*even-t(3)**3/6*lap
    row(neven+1:)=odd(:nbasis-neven)
    do family=0,1
      associate(q=>row(family*neven+1:))
        do j=0,4-family
          k=4-family-j
          do a=k-1,0,-1
            do i=a,k-1
              q(term(i+1,j))=q(term(i+1,j))+t(1)*q(term(i,j))
            end do
          end do
        end do
        do i=0,4-family
          k=4-family-i
          do a=k-1,0,-1
            do j=a,k-1
              q(term(i,j+1))=q(term(i,j+1))+t(2)*q(term(i,j))
            end do
          end do
        end do
      end associate
    end do

  contains
    ! The row of the plane Laplacian of x^i y^j.
    subroutine laplacian(p, l)
      real(real64), intent(in) :: p(neven)
      real(real64), intent(out) :: l(neven)
      integer :: i, j, k
      l=0
      do k=2,4
        do j=0,k
          i=k-j
          if (i>1) l(term(i,j))=l(term(i,j))+i*(i-1)*p(term(i-2,j))
          if (j>1) l(term(i,j))=l(term(i,j))+j*(j-1)*p(term(i,j-2))
        end do
      end do
    end subroutine
  end subroutine

  ! b=A^{-1}b by elimination with partial pivoting.
  subroutine solve(n, nrhs, A, b)
    integer, intent(in) :: n, nrhs
    real(real64), intent(inout) :: A(n,n), b(n,nrhs)
    real(real64) :: factor, swapa(n), swapb(nrhs)
    integer :: i, k, p
    do k=1,n
      p=k-1+maxloc(abs(A(k:,k)),1)
      swapa=A(k,:); A(k,:)=A(p,:); A(p,:)=swapa
      swapb=b(k,:); b(k,:)=b(p,:); b(p,:)=swapb
      do i=1,n
        if (i==k) cycle
        factor=A(i,k)/A(k,k)
        A(i,:)=A(i,:)-factor*A(k,:)
        b(i,:)=b(i,:)-factor*b(k,:)
      end do
    end do
    do k=1,n
      b(k,:)=b(k,:)/A(k,k)
    end do
  end subroutine

  pure function cross(u, v) result(w)
    real(real64), intent(in) :: u(3), v(3)
    real(real64) :: w(3)
    w=[u(2)*v(3)-u(3)*v(2),u(3)*v(1)-u(1)*v(3),u(1)*v(2)-u(2)*v(1)]
  end function

  ! From linepot16's SSQ weights at the nodes tgl of each edge, weights at the
  ! 12 GL4 nodes for a cubic along each edge: v1 against the cubic over R, v3
  ! over R^3 with the vector c=r x tau, vr with r, and v5 over R^5 with
  ! 3/2 (c_i r_j+c_j r_i) for xx, xy, xz, yy, yz; tau=dr/du. Where the root z
  ! of R^2 is nonreal, w1 serves every power and the moments K3 and K5 in
  ! correction complete them. For G/|t-z|^3 the remainder is Im(K3 G(z))/Im(z)
  ! and for G/|t-z|^5
  !   Im((K5-Im(eta)/Im(z)) G(z)+eta G'(z))/Im(z), eta=K3/(2i Im(z)),
  ! with G=N H^(-p/2) for the numerator N and H=R^2/|t-z|^2. The edge is the
  ! cubic through sxbd and z the root of the degree-7 edge next to it, so R^2 is
  ! made 0 at z. R^2=(t-z)(t-conjg(z))H gives
  ! H(z)=r.tau/(i Im(z)) and H'(z)=(tau.tau+r.r''-H)/(2i Im(z)).
  ! With moments the pairs with rfc < 4 take their integrals of t^k/R^3 and
  ! t^k/R^5 as weights at the GL6 nodes, exact for degree 5, and the others
  ! find w1, troot and correction one after the other, edge by edge.
  subroutine edge_weights(m, tx, sxbd, dsxbd, tgl, w1, v1, rfc, troot, correction, v3, vr, v5, moments)
    integer, parameter :: g=4, first(5)=[1,1,1,2,2], second(5)=[1,2,3,2,3]
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(3,m), sxbd(3,g,3), dsxbd(3,g,3), tgl(nedge), w1(nedge,3,m)
    real(real64), intent(out) :: v1(3*g,m)
    integer(int64), intent(in), optional :: rfc(3,m)
    complex(real64), intent(in), optional :: troot(3,m), correction(:,:,:)
    real(real64), intent(out), optional :: v3(3,3*g,m), vr(3,3*g,m), v5(5,3*g,m)
    real(real64), intent(in), optional, contiguous :: moments(:,:,:)
    real(real64) :: s(3,0:7,3), rr(0:14,3), r(3), tau(3), c(3), r2, beta, w, x(3), y(3), mono(0:g-1,g), hermite(0:7,8)
    real(real64) :: s1(0:g-1), s3(3,0:g-1), sr(3,0:g-1), s5(5,0:g-1), power(0:g-1)
    complex(real64) :: z, h, hp, rz(3), tz(3), az(3), cz(3), cp(3), k3, k5(0:1), eta, f(5), fp(5), pz(0:g-1), dz(0:g-1)
    real(real64) :: t6(npanel), lagrange(npanel,npanel), t, wr3, wr5, q(0:14)
    logical :: swap, panel
    integer(int64) :: j, at, next(3)
    integer :: e, i, k, ie, ij

    call gl4_monomials(mono,hermite)
    if (present(moments)) then
      do j=1,m
        v1(:,j)=reshape(matmul(transpose(mono),moments(:g,:,j)),[3*g])
      end do
      if (.not.present(v3)) return
      call panel_nodes(t6,lagrange)
      next=[(1+count(rfc(:e-1,:)==4,kind=int64),e=1,3)]
    end if
    do e=1,3
      s(:,:,e)=matmul(sxbd(:,:,e),transpose(hermite(:,:4)))+matmul(dsxbd(:,:,e),transpose(hermite(:,5:)))
      rr(:,e)=0
      do i=1,7
        rr(i+1:i+7,e)=rr(i+1:i+7,e)+matmul(s(:,i,e),s(:,1:,e))
      end do
    end do
    do j=1,m
      do e=1,3
        swap=.false.
        panel=.false.
        at=e+3*(j-1)
        if (present(moments)) then
          panel=rfc(e,j)<4
          at=next(e)
          if (.not.panel) next(e)=next(e)+1
        end if
        ie=int(1+mod(at-1,3_int64))
        ij=int(1+(at-1)/3)
        if (present(rfc)) swap=rfc(e,j)==4
        if (swap) swap=aimag(troot(ie,ij))/=0
        ! moments in t^i
        s1=0
        s3=0
        sr=0
        s5=0
        do k=1,merge(npanel,nedge,panel)
          if (panel) then
            t=t6(k)
          else
            t=tgl(k)
          end if
          power=t**[(i,i=0,g-1)]
          r=0
          tau=0
          do i=7,0,-1
            tau=tau*t+r
            r=r*t+s(:,i,e)
          end do
          r=r-tx(:,j)
          if (panel) then
            wr3=sum(lagrange(:,k)*moments(5:4+npanel,e,j))
            if (present(v5)) wr5=sum(lagrange(:,k)*moments(5+npanel:,e,j))
          else
            ! A target on the node counts as 1e-13 away.
            r2=max(sum(r**2),1.0e-26_real64*sum(tau**2))
            w=w1(k,ie,ij)/sqrt(r2)
            s1=s1+w*power
            wr3=w/r2
            wr5=wr3/r2
          end if
          if (.not.present(v3)) cycle
          c=cross(r,tau)
          do i=0,g-1
            s3(:,i)=s3(:,i)+(wr3*power(i))*c
            sr(:,i)=sr(:,i)+(wr3*power(i))*r
          end do
          if (.not.present(v5)) cycle
          do i=0,g-1
            s5(:,i)=s5(:,i)+(1.5_real64*wr5*power(i))*(c(first)*r(second)+c(second)*r(first))
          end do
        end do
        if (swap.and.present(v3)) then
          z=troot(ie,ij)
          beta=aimag(z)
          rz=0
          tz=0
          az=0
          do i=7,0,-1
            az=az*z+2*tz
            tz=tz*z+rz
            rz=rz*z+s(:,i,e)
          end do
          rz=rz-tx(:,j)
          ! Restore r(z).r(z)=0.
          x=real(rz,real64)
          y=aimag(rz)
          x=x-y*(sum(x*y)/sum(y*y))
          rz=cmplx(x*sqrt(sum(y*y)/max(sum(x*x),1.0e-32_real64*sum(y*y))),y,real64)
          ! H=R^2/((t-z)(t-conjg(z))) as the quotient q of the polynomials, and H' at z. r.r'/(i beta) is the same H, but
          ! in line with an edge beta is 1e-15 and it divides rounding.
          q=0
          h=0
          hp=0
          do i=12,0,-1
            q(i)=rr(i+2,e)+2*real(z,real64)*q(i+1)-(real(z,real64)**2+beta**2)*q(i+2)
            if (i<6) q(i)=q(i)+2*sum((s(:,0,e)-tx(:,j))*s(:,i+2,e))
            hp=hp*z+h
            h=h*z+q(i)
          end do
          cz=wedge(rz,tz)
          pz=z**[(i,i=0,g-1)]
          k3=correction(1,ie,ij)/(beta*h*sqrt(h))
          do i=0,g-1
            s3(:,i)=s3(:,i)+aimag(pz(i)*(k3*cz))
            sr(:,i)=sr(:,i)+aimag(pz(i)*(k3*rz))
          end do
          if (present(v5)) then
            cp=wedge(rz,az)
            dz=[(0.0_real64,0.0_real64),(1.0_real64,0.0_real64),2*z,3*z*z]
            eta=correction(1,ie,ij)/cmplx(0,2*beta,real64)
            k5(1)=1.5_real64*eta/(beta*h*h*sqrt(h))
            k5(0)=1.5_real64*(correction(2,ie,ij)-aimag(eta)/beta-2.5_real64*eta*hp/h)/(beta*h*h*sqrt(h))
            f=cz(first)*rz(second)+cz(second)*rz(first)
            fp=cp(first)*rz(second)+cp(second)*rz(first)+cz(first)*tz(second)+cz(second)*tz(first)
            do i=0,g-1
              s5(:,i)=s5(:,i)+aimag(pz(i)*(k5(0)*f+k5(1)*fp)+dz(i)*(k5(1)*f))
            end do
          end if
        end if
        if (.not.present(moments)) v1((e-1)*g+1:e*g,j)=matmul(s1,mono)
        if (present(v3)) v3(:,(e-1)*g+1:e*g,j)=matmul(s3,mono)
        if (present(vr)) vr(:,(e-1)*g+1:e*g,j)=matmul(sr,mono)
        if (present(v5)) v5(:,(e-1)*g+1:e*g,j)=matmul(s5,mono)
      end do
    end do
  contains
    pure function wedge(u, v) result(w)
      complex(real64), intent(in) :: u(3), v(3)
      complex(real64) :: w(3)
      w=[u(2)*v(3)-u(3)*v(2),u(3)*v(1)-u(1)*v(3),u(1)*v(2)-u(2)*v(1)]
    end function
  end subroutine

  ! p(i,k): coefficient of t^i in the cubic that is 1 at GL4 node k. h(i,k) and h(i,4+k): that in the polynomial of
  ! degree 7 whose value, or slope, is 1 at node k, all other values and slopes there 0. They give the edge.
  subroutine gl4_monomials(p, h)
    real(real64), intent(inout) :: p(0:3,4), h(0:7,8)
    real(real64) :: t(4), o(3)
    integer :: i, k
    t(3)=sqrt((3-2*sqrt(1.2_real64))/7)
    t(4)=sqrt((3+2*sqrt(1.2_real64))/7)
    t(1:2)=-t([4,3])
    h=0
    do k=1,4
      o=pack(t,[(i/=k,i=1,4)])
      p(:,k)=[-product(o),o(1)*o(2)+o(1)*o(3)+o(2)*o(3),-sum(o),1.0_real64]/product(t(k)-o)
      do i=0,3
        h(i:i+3,k)=h(i:i+3,k)+p(i,k)*p(:,k)
        h(i+1:i+4,4+k)=h(i+1:i+4,4+k)+p(i,k)*p(:,k)
      end do
      h(:,4+k)=h(:,4+k)-t(k)*h(:,k)
      h(:,k)=h(:,k)-2*(p(1,k)+t(k)*(2*p(2,k)+t(k)*3*p(3,k)))*h(:,4+k)
    end do
  end subroutine

  ! The Gauss-Legendre nodes t, and in lagrange(:,l) the coefficients of t^k,
  ! k=0:size(t)-1, of the polynomial that is 1 at t(l) and 0 at the others.
  subroutine panel_nodes(t, lagrange)
    real(real64), intent(out) :: t(:), lagrange(0:,:)
    real(real64) :: p0, p1, p2
    integer :: i, k, l, n, np

    np=size(t)
    do i=1,np
      t(i)=-cos(acos(-1._real64)*(i-0.25_real64)/(np+0.5_real64))
      do n=1,8
        p0=1
        p1=t(i)
        do k=2,np
          p2=((2*k-1)*t(i)*p1-(k-1)*p0)/k
          p0=p1
          p1=p2
        end do
        t(i)=t(i)-p1*(t(i)**2-1)/(np*(t(i)*p1-p0))
      end do
    end do
    do l=1,np
      lagrange(:,l)=[1._real64,(0._real64,k=1,np-1)]
      do i=1,np
        if (i==l) cycle
        lagrange(1:,l)=lagrange(:np-2,l)-t(i)*lagrange(1:,l)
        lagrange(0,l)=-t(i)*lagrange(0,l)
      end do
      lagrange(:,l)=lagrange(:,l)/product(t(l)-t,mask=[(i/=l,i=1,np)])
    end do
  end subroutine

  ! Fill the recurrence and LocLoc tables on first use. The lock works only in a build with OpenMP, so call this once
  ! before starting threads.
  subroutine order4_tables()
    if (have_tables) return
    !$omp critical (qa4_tables)
    if (.not.have_tables) then
      call harmonic_recurrence(legendre_first,legendre_second)
      call locloc_tables(factors)
      ! The harmonics of -t, with x = -t([2,3,1]), by solid_harmonics'
      ! recurrence on polynomials: xy = -t2 - i t3, x(3) = -t1.
      block
        complex(real64) :: poly(nmono,0:nterms-1,0:nterms-1)
        integer :: exponent(3,nmono), shift(nmono,3), e(3), d, i, j, mono, beta, n, p
        mono=0
        do d=0,nterms-1
          do i=d,0,-1
            do j=d-i,0,-1
              mono=mono+1
              exponent(:,mono)=[i,j,d-i-j]
            end do
          end do
        end do
        ! shift(beta,v) is the index of t^beta t_v, 0 beyond degree 3.
        shift=0
        do beta=1,nmono
          do i=1,3
            e=exponent(:,beta)
            e(i)=e(i)+1
            do mono=1,nmono
              if (all(exponent(:,mono) == e)) shift(beta,i)=mono
            end do
          end do
        end do
        poly=zero
        poly(1,0,0)=one
        do p=0,nterms-1
          if (p > 0) then
            do beta=monomial_first(p-1),monomial_first(p)-1
              poly(shift(beta,2),p,p)=poly(shift(beta,2),p,p)+legendre_first(p,p)*poly(beta,p-1,p-1)
              poly(shift(beta,3),p,p)=poly(shift(beta,3),p,p)+legendre_first(p,p)*(0.0_real64,1.0_real64)*poly(beta,p-1,p-1)
            end do
          end if
          if (p < nterms-1) then
            do beta=monomial_first(p),monomial_first(p+1)-1
              poly(shift(beta,1),p+1,p)=poly(shift(beta,1),p+1,p)-legendre_first(p+1,p)*poly(beta,p,p)
            end do
          end if
          do n=p+2,nterms-1
            do beta=monomial_first(n-1),monomial_first(n)-1
              poly(shift(beta,1),n,p)=poly(shift(beta,1),n,p)-legendre_first(n,p)*poly(beta,n-1,p)
            end do
            do beta=monomial_first(n-2),monomial_first(n-1)-1
              do i=1,3
                mono=shift(shift(beta,i),i)
                poly(mono,n,p)=poly(mono,n,p)-legendre_second(n,p)*poly(beta,n-2,p)
              end do
            end do
          end do
        end do
        harmonic_poly_real=real(poly,real64)
        harmonic_poly_imag=aimag(poly)
      end block
      ! The harmonics of x of degree 0:4, with solid_harmonics' axes x([2,3,1]):
      ! xy = t2 + i t3, x(3) = t1. Their gradients in the global axes give
      ! the edge basis as polynomials, fbd's rows (l,k), k=-l:0, being the
      ! conjugates of the orders -k.
      block
        integer, parameter :: nfull=35
        complex(real64) :: poly(nfull,0:nterms,0:nterms), h(nfull), grad(nmono,3)
        integer :: exponent(3,nfull), shift(nfull,3), lower(nfull,3), e(3), d, i, j, mono, beta, n, p, row, l, k
        mono=0
        do d=0,nterms
          do i=d,0,-1
            do j=d-i,0,-1
              mono=mono+1
              exponent(:,mono)=[i,j,d-i-j]
            end do
          end do
        end do
        shift=0
        lower=0
        do beta=1,nfull
          do i=1,3
            e=exponent(:,beta)
            e(i)=e(i)+1
            do mono=1,nfull
              if (all(exponent(:,mono) == e)) shift(beta,i)=mono
            end do
            e=exponent(:,beta)
            e(i)=e(i)-1
            do mono=1,nmono
              if (all(exponent(:,mono) == e)) lower(beta,i)=mono
            end do
          end do
        end do
        poly=zero
        poly(1,0,0)=one
        do p=0,nterms
          if (p > 0) then
            do beta=monomial_first(p-1),monomial_first(p)-1
              poly(shift(beta,2),p,p)=poly(shift(beta,2),p,p)-legendre_first(p,p)*poly(beta,p-1,p-1)
              poly(shift(beta,3),p,p)=poly(shift(beta,3),p,p)-legendre_first(p,p)*(0.0_real64,1.0_real64)*poly(beta,p-1,p-1)
            end do
          end if
          if (p < nterms) then
            do beta=monomial_first(p),monomial_first(p+1)-1
              poly(shift(beta,1),p+1,p)=poly(shift(beta,1),p+1,p)+legendre_first(p+1,p)*poly(beta,p,p)
            end do
          end if
          do n=p+2,nterms
            do beta=monomial_first(n-1),monomial_first(n)-1
              poly(shift(beta,1),n,p)=poly(shift(beta,1),n,p)+legendre_first(n,p)*poly(beta,n-1,p)
            end do
            do beta=monomial_first(n-2),monomial_first(n-1)-1
              do i=1,3
                mono=shift(shift(beta,i),i)
                poly(mono,n,p)=poly(mono,n,p)-legendre_second(n,p)*poly(beta,n-2,p)
              end do
            end do
          end do
        end do
        ! MD's gradients of the harmonics of order p>=1, without conjugation.
        md_poly=0.0_real64
        do l=1,nterms
          do p=1,l
            grad=zero
            do beta=monomial_first(l),monomial_first(l)+(l+1)*(l+2)/2-1
              do i=1,3
                if (exponent(i,beta) > 0) grad(lower(beta,i),i)=grad(lower(beta,i),i)+exponent(i,beta)*poly(beta,l,p)
              end do
            end do
            md_poly(:,:,l*(l-1)/2+p)=aimag(grad)
          end do
        end do
        row=3
        do l=2,nterms
          do k=-l,0
            row=row+1
            h=conjg(poly(:,l,-k))
            grad=zero
            do beta=monomial_first(l),monomial_first(l)+(l+1)*(l+2)/2-1
              do i=1,3
                if (exponent(i,beta) > 0) grad(lower(beta,i),i)=grad(lower(beta,i),i)+exponent(i,beta)*h(beta)
              end do
            end do
            gradient_poly_real(:,:,row)=real(grad,real64)
            gradient_poly_imag(:,:,row)=aimag(grad)
          end do
        end do
      end block
      ! field_map and linear_map: run the translation and the edge basis on
      ! the monomials once for each entry of a.
      block
        real(real64) :: unit(4,nsource), coeff(nsource,4), at_real(nmono,4,ncoeff), at_imag(nmono,4,ncoeff)
        real(real64) :: entry_real(nmono), entry_imag(nmono), node_coeff(nmono), node_coeff_all(nmono,nquad_mono,3)
        real(real64) :: linear_poly(3,nmono), asvestas_poly(nmono), factor, conjugate_sign, ar, ai
        complex(real64) :: q(4)
        integer :: j, l, k, n, p, row, col, degree, c, pp, lo, hi, beta, used, mode, f, e, alpha, jj
        integer, parameter :: cross_part(3,3)=reshape([1,4,3, 4,1,2, 3,2,1],[3,3])
        real(real64), parameter :: cross_sign(3,3)=reshape([1,-1,1, 1,1,-1, -1,1,1],[3,3])

        e=0
        do n=2,nterms
          field_first(n)=e+1
          do beta=1,monomial_first(min(2,n-2)+1)-1
            degree=count(beta >= monomial_first(1:nterms))
            do alpha=monomial_first(n-1-degree),monomial_first(n-degree)-1
              do f=1,3
                e=e+1
                field_alpha(e)=alpha
                field_beta(e)=beta
                field_component(e)=f
              end do
            end do
          end do
        end do
        field_first(nterms+1)=e+1
        if (e /= nfield) error stop 'quatapprox16: order-4 field entries'
        do n=1,nterms+1
          linear_first(n)=4*(monomial_first(n-1)-1)+1
        end do
        field_map=0.0_real64
        linear_map=0.0_real64
        do j=1,4*nsource
          unit=0.0_real64
          unit(mod(j-1,4)+1,(j-1)/4+1)=1.0_real64
          coeff=transpose(unit)
          coeff(:,2:4)=-coeff(:,2:4)
          ! RRQ's DLP omits the degree-zero row. Each entry adds i*conjg(D) times
          ! the coefficient, so Re(conjg(at)*Ialpha) gives Im(D*Ialpha). Harmonics
          ! of degree d hold only the monomials of degree d, and a row of degree l
          ! only those of degree up to 4-l.
          row=1
          do l=1,nterms
            do k=-l,0
              row=row+1
              at_real(:monomial_first(nterms-l+1)-1,:,row)=0.0_real64
              at_imag(:monomial_first(nterms-l+1)-1,:,row)=0.0_real64
              do n=l,nterms
                degree=n-l
                lo=monomial_first(degree)
                hi=monomial_first(degree+1)-1
                do pp=1,min(n,degree+k)
                  col=n*(n-1)/2+pp
                  factor=factors(row,col,1)
                  entry_imag(lo:hi)=factor*harmonic_poly_imag(lo:hi,degree,pp-k)
                  do c=1,4
                    at_real(lo:hi,c,row)=at_real(lo:hi,c,row)+entry_imag(lo:hi)*coeff(col,c)
                  end do
                  ! Physical order-zero edge moments are real.
                  if (k == 0) cycle
                  entry_real(lo:hi)=factor*harmonic_poly_real(lo:hi,degree,pp-k)
                  do c=1,4
                    at_imag(lo:hi,c,row)=at_imag(lo:hi,c,row)+entry_real(lo:hi)*coeff(col,c)
                  end do
                end do
                if (k == 0) cycle
                do pp=max(1,-degree-k),min(n,degree-k)
                  col=n*(n-1)/2+pp
                  ! factors*conjg(harmonics(degree,pp+k)), harmonics(degree,-q)
                  ! being the conjugate of harmonics(degree,q).
                  conjugate_sign=merge(-1.0_real64,1.0_real64,pp+k >= 0)
                  factor=factors(row,col,2)
                  entry_real(lo:hi)=factor*harmonic_poly_real(lo:hi,degree,abs(pp+k))
                  entry_imag(lo:hi)=(conjugate_sign*factor)*harmonic_poly_imag(lo:hi,degree,abs(pp+k))
                  do c=1,4
                    at_real(lo:hi,c,row)=at_real(lo:hi,c,row)-entry_imag(lo:hi)*coeff(col,c)
                    at_imag(lo:hi,c,row)=at_imag(lo:hi,c,row)-entry_real(lo:hi)*coeff(col,c)
                  end do
                end do
              end do
            end do
          end do

          ! RRQ replaces the two packed degree-one moments with w1 and Asvestas terms.
          linear_poly=0.0_real64
          asvestas_poly=0.0_real64
          do beta=1,nmono
            do k=1,2
              q=conjg(cmplx(at_real(beta,:,k+1),at_imag(beta,:,k+1),real64))
              linear_poly(:,beta)=linear_poly(:,beta)+edge_field(q,linear_basis(:,k))
              asvestas_poly(beta)=asvestas_poly(beta)+real(sum(q(2:4)*linear_basis(:,k)),real64)
            end do
          end do

          linear_poly=0.0_real64
          asvestas_poly=0.0_real64
          do beta=1,nmono
            do k=1,2
              q=conjg(cmplx(at_real(beta,:,k+1),at_imag(beta,:,k+1),real64))
              linear_poly(:,beta)=linear_poly(:,beta)+edge_field(q,linear_basis(:,k))
              asvestas_poly(beta)=asvestas_poly(beta)+real(sum(q(2:4)*linear_basis(:,k)),real64)
            end do
          end do
          do beta=1,nquad_mono
            used=3
            if (beta < monomial_first(2)) used=7
            if (beta == 1) used=nhigher
            do f=1,3
              node_coeff=0.0_real64
              do mode=1,used
                row=mode+3
                lo=monomial_first(row_degree(row)-1)
                hi=monomial_first(row_degree(row))-1
                do c=1,3
                  ! Gradient component c pairs with quaternion component cross_part(c,f).
                  p=cross_part(c,f)
                  ar=cross_sign(c,f)*at_real(beta,p,row)
                  ai=cross_sign(c,f)*at_imag(beta,p,row)
                  node_coeff(lo:hi)=node_coeff(lo:hi)+(gradient_poly_real(lo:hi,c,row)*ar+gradient_poly_imag(lo:hi,c,row)*ai)
                end do
              end do
              node_coeff_all(:,beta,f)=node_coeff
            end do
          end do

          ! The entry's source degree n gives its place jj among a's entries.
          col=(j-1)/4+1
          n=1
          do while (col > n*(n+1)/2)
            n=n+1
          end do
          jj=j-4*(n*(n-1)/2)
          do e=linear_first(n),linear_first(n+1)-1
            beta=(e-1)/4+1
            if (mod(e-1,4) < 3) then
              linear_map(e,jj)=linear_poly(mod(e-1,4)+1,beta)
            else
              linear_map(e,jj)=asvestas_poly(beta)
            end if
          end do
          if (n < 2) cycle
          do e=field_first(n),field_first(n+1)-1
            field_map(e,jj)=node_coeff_all(field_alpha(e),field_beta(e),field_component(e))
          end do
        end do
      end block
      ! The rows' nonzero entries, jj ascending; the entry's place in a is
      ! 4 n(n-1)/2 + jj for the source degree n of the row.
      block
        integer :: e, jj, n, count
        field_index=1
        field_value=0.0_real64
        linear_index=1
        linear_value=0.0_real64
        do n=2,nterms
          do e=field_first(n),field_first(n+1)-1
            count=0
            do jj=1,4*n
              if (field_map(e,jj) == 0.0_real64) cycle
              count=count+1
              if (count > row_nonzero) error stop 'qa4 order4_tables: a field_map row has more than four entries'
              field_index(count,e)=4*(n*(n-1)/2)+jj
              field_value(count,e)=field_map(e,jj)
            end do
          end do
        end do
        do n=1,nterms
          do e=linear_first(n),linear_first(n+1)-1
            count=0
            do jj=1,4*n
              if (linear_map(e,jj) == 0.0_real64) cycle
              count=count+1
              if (count > row_nonzero) error stop 'qa4 order4_tables: a linear_map row has more than four entries'
              linear_index(count,e)=4*(n*(n-1)/2)+jj
              linear_value(count,e)=linear_map(e,jj)
            end do
          end do
        end do
      end block
      ! The rows of G's coefficients on harmonics. A monomial's row serves the
      ! harmonic it starts: slope for the terms along an edge as the kernel
      ! writes them, scale for the Asvestas term's derivatives.
      block
        integer, parameter :: start(15)=[2,3,4,5,6,7,8,9,11,12,13,14,15,17,18]
        real(real64), parameter :: slope(15)=[1,1,1,-2,1,1,-2,1,-3,-1,1,-1,1,-3,1]
        real(real64), parameter :: t=1.0_real64/3, scale(15)=[1.0_real64,1.0_real64,1.0_real64,1.0_real64,0.5_real64, &
             0.5_real64,1.0_real64,0.5_real64,1.0_real64,t,t,t,t/2,1.0_real64,t]
        integer :: b, e, row
        harmonic_index(:,46:48)=linear_index(:,1:3)
        harmonic_value(:,46:48)=linear_value(:,1:3)
        harmonic_index(:,49)=linear_index(:,4)
        harmonic_value(:,49)=linear_value(:,4)
        do b=1,15
          do e=1,nfield
            if (field_beta(e) /= 1.or.field_alpha(e) /= start(b)) cycle
            row=3*(b-1)+field_component(e)
            harmonic_index(:,row)=field_index(:,e)
            harmonic_value(:,row)=slope(b)*field_value(:,e)
          end do
          harmonic_index(:,49+b)=linear_index(:,4*start(b))
          harmonic_value(:,49+b)=scale(b)*linear_value(:,4*start(b))
        end do
      end block
      ! The rows of the monomials with z to the power 0 or 1, by entry of a.
      block
        integer, parameter :: harmonic(nmono)=[1,2,3,4,5,6,7,8,9,0,10,11,12,13,14,0,15,16,0,0]
        integer :: e, i, k, a, b, term, count
        count=0
        do i=1,nfit
          adjoint_first(i)=count+1
          do e=1,nfield+nlinear
            if (e <= nfield) then
              a=harmonic(field_alpha(e))
              b=harmonic(field_beta(e))
              if (a == 0.or.b == 0) cycle
              term=3*(a-2)+field_component(e)
              if (b > 1) term=term+45+24*(b-2)
              if (b > 4) term=term-15*(b-5)
            else
              b=harmonic((e-nfield-1)/4+1)
              if (b == 0) cycle
              term=nadjoint_field+4*(b-1)+mod(e-nfield-1,4)+1
            end if
            do k=1,row_nonzero
              if (e <= nfield) then
                if (field_index(k,e) /= i.or.field_value(k,e) == 0.0_real64) cycle
              else
                if (linear_index(k,e-nfield) /= i.or.linear_value(k,e-nfield) == 0.0_real64) cycle
              end if
              count=count+1
              if (count > nadjoint) error stop 'quatapprox16: order-4 adjoint entries'
              adjoint_term(count)=term
              if (e <= nfield) then
                adjoint_value(count)=field_value(k,e)
              else
                adjoint_value(count)=linear_value(k,e-nfield)
              end if
            end do
          end do
        end do
        adjoint_first(nfit+1)=count+1
        if (count /= nadjoint) error stop 'quatapprox16: order-4 adjoint entries'
      end block
      have_tables=.true.
    end if
    !$omp end critical (qa4_tables)
  end subroutine

  ! loclocprecomp's factors with the DLP t-integral ratio (l-2)!(n-l)!/(n-1)!
  ! for the rows of degree l>1.
  subroutine locloc_tables(table)
    real(real64), intent(out) :: table(ncoeff,nsource,2)
    real(real64) :: factorial(0:2*nterms), sqrt_factorial(0:2*nterms), anm(0:nterms,-nterms:nterms)
    real(real64) :: ratio
    integer :: n, p, l, k, q, row, col, degree, branch, parity

    table=0.0_real64
    sqrt_factorial(0)=1.0_real64
    factorial(0)=1.0_real64
    do n=1,2*nterms
      sqrt_factorial(n)=sqrt_factorial(n-1)*sqrt(real(n,real64))
      factorial(n)=factorial(n-1)*n
    end do
    do n=0,nterms
      do p=-n,n
        anm(n,p)=(-1.0_real64)**n/(sqrt_factorial(n-p)*sqrt_factorial(n+p))
      end do
    end do
    row=1
    do l=1,nterms
      do k=-l,0
        row=row+1
        do n=l,nterms
          degree=n-l
          ratio=1.0_real64
          if (l > 1) ratio=factorial(l-2)*factorial(degree)/factorial(n-1)
          do p=1,n
            col=n*(n-1)/2+p
            do branch=1,2
              q=k
              if (branch == 2) q=-k
              if (abs(p-q) > degree) cycle
              parity=(p-abs(p-q)-abs(q))/2+n+l
              table(row,col,branch)=(-1.0_real64)**parity*anm(degree,p-q)*anm(l,q)/anm(n,p)*ratio
            end do
          end do
        end do
      end do
    end do
  end subroutine

  subroutine harmonic_recurrence(first, second)
    real(real64), intent(out) :: first(0:nterms,0:nterms), second(0:nterms,0:nterms)
    real(real64) :: normalization
    integer :: p, n

    first=0.0_real64
    second=0.0_real64
    do p=0,nterms
      if (p > 0) first(p,p)=sqrt(real(2*p-1,real64)/(2*p))
      if (p < nterms) first(p+1,p)=sqrt(real(2*p+1,real64))
      do n=p+2,nterms
        normalization=sqrt(real((n-p)*(n+p),real64))
        first(n,p)=real(2*n-1,real64)/normalization
        second(n,p)=sqrt(real((n+p-1)*(n-p-1),real64))/normalization
      end do
    end do
  end subroutine

  pure function edge_field(q, f) result(field)
    complex(real64), intent(in) :: q(4), f(3)
    real(real64) :: field(3)
    ! Real part of q(1)*f + q(2:4) cross f, with q already conjugated.
    field(1)=real(q(1)*f(1)+q(3)*f(3)-q(4)*f(2),real64)
    field(2)=real(q(1)*f(2)-q(2)*f(3)+q(4)*f(1),real64)
    field(3)=real(q(1)*f(3)+q(2)*f(2)-q(3)*f(1),real64)
  end function

end module

! ======== Stokes ========

! The steps of qa_sto3d_build_fit_r64 and qa_sto3d_translate_edge_integrand_r64 at order 4.
module qa4_sto3d_mod
  use, intrinsic :: iso_fortran_env, only: real64, int64, int32
  use qa4_lap3d_mod, only: harmonic_basis, harmonic_gradient, gl4_monomials, panel_nodes, npanel, cross, qa4_lap3d_fit_nodes
  implicit none
  public
  ! The kernels, rrq4_mod's numbers.
  integer, parameter :: QA4_STO3DDLP=10, QA4_STO3DSLP=11, QA4_STO3DSLPN=12, QA4_STO3DDLPN=13

  integer, parameter :: nsource=10, nbasis=25, nedge=8, nb=12
  ! The DLPn's moments of 1/R^3 and 1/R^5 on the uniform levels, as npanel.
  integer, parameter :: npanel_dlpn=8

contains

  ! The data of the seven fits of a traction: h is the SLPn's density f, or the
  ! DLPn's g with twice=2 and the density f.
  subroutine traction_data(twice, sx, snx, rts, rps, sxbd, dsxbd, du, dv, edge_p, h, rhs, v, f)
    real(real64), intent(in) :: twice, sx(3,nsource), snx(3,nsource), rts(3,nsource), rps(3,nsource), sxbd(3,nb), dsxbd(3,nb)
    real(real64), intent(in) :: du(nsource,nsource), dv(nsource,nsource), edge_p(nb,nsource), h(3,nsource)
    real(real64), intent(out) :: rhs(nbasis,7), v(2,nb)
    real(real64), intent(in), optional :: f(3,nsource)
    real(real64) :: grad(3,3,nsource), curve(3,3,nsource), normal(3,nb), he(3,nb), fe(3,nb), s, slope
    integer :: i, j

    normal=matmul(snx,transpose(edge_p))
    he=matmul(h,transpose(edge_p))
    do i=1,nb
      v(1,i)=sum(dsxbd(:,i)*cross(normal(:,i),he(:,i)))
      v(2,i)=sum(normal(:,i)*he(:,i))
    end do
    call surface_gradient(snx,rts,rps,du,dv,h,grad)
    call surface_gradient(snx,rts,rps,du,dv,snx,curve)
    rhs=0
    do i=1,nsource
      s=sum(snx(:,i)*h(:,i))
      slope=grad(1,1,i)+grad(2,2,i)+grad(3,3,i)-(curve(1,1,i)+curve(2,2,i)+curve(3,3,i))*s
      rhs(i,1)=s
      rhs(nsource+i,1)=slope
      rhs(i,2:4)=twice*sx(:,i)*s
      rhs(nsource+i,2:4)=twice*sx(:,i)*slope+h(:,i)-twice*snx(:,i)*s
      rhs(nsource+i,5:7)=h(:,i)
    end do
    do i=1,5
      j=qa4_lap3d_fit_nodes(i)
      rhs(2*nsource+i,1)=v(2,j)
      rhs(2*nsource+i,2:4)=twice*sxbd(:,j)*v(2,j)
    end do
    if (present(f)) then
      fe=matmul(f,transpose(edge_p))
      do i=1,3
        rhs(:nsource,1+i)=rhs(:nsource,1+i)-f(i,:)
        rhs(:nsource,4+i)=-f(i,:)
        rhs(2*nsource+1:,1+i)=rhs(2*nsource+1:,1+i)-fe(i,qa4_lap3d_fit_nodes)
        rhs(2*nsource+1:,4+i)=-fe(i,qa4_lap3d_fit_nodes)
      end do
    end if
  end subroutine

  ! The gradients g of the functions phi and tau x grad phi at the edge nodes.
  subroutine fit_gradients(nf, sxbd, dsxbd, phi, g, edge)
    integer, intent(in) :: nf
    real(real64), intent(in) :: sxbd(3,nb), dsxbd(3,nb), phi(nbasis,nf)
    real(real64), intent(out) :: g(nbasis,nf,3), edge(3,nb,nf)
    real(real64) :: h(nbasis), value(nf,3)
    integer :: i, j

    call harmonic_gradient(nf,phi,g)
    do i=1,nb
      call harmonic_basis(sxbd(:,i),h)
      do j=1,3
        value(:,j)=matmul(h,g(:,:,j))
      end do
      do j=1,nf
        edge(:,i,j)=cross(dsxbd(:,i),value(j,:))
      end do
    end do
  end subroutine

  ! grad(i,j,:) is component i of the surface gradient of f_j at the nodes.
  subroutine surface_gradient(snx, rts, rps, du, dv, f, grad)
    real(real64), intent(in) :: snx(3,nsource), rts(3,nsource), rps(3,nsource), du(nsource,nsource), dv(nsource,nsource)
    real(real64), intent(in) :: f(3,nsource)
    real(real64), intent(out) :: grad(3,3,nsource)
    real(real64) :: fu(3,nsource), fv(3,nsource), a(3), b(3), jacobian
    integer :: i, j

    fu=matmul(f,transpose(du))
    fv=matmul(f,transpose(dv))
    do i=1,nsource
      jacobian=sum(cross(rts(:,i),rps(:,i))*snx(:,i))
      a=cross(rps(:,i),snx(:,i))/jacobian
      b=cross(snx(:,i),rts(:,i))/jacobian
      do j=1,3
        grad(:,j,i)=a*fu(j,i)+b*fv(j,i)
      end do
    end do
  end subroutine

  pure function stokes_g(n, grad) result(g)
    real(real64), intent(in) :: n(3), grad(3,3)
    real(real64) :: g(3)
    g=matmul(grad,n)-(grad(1,1)+grad(2,2)+grad(3,3))*n
  end function

  ! Add the terms over R^3 and R^5 of the DLP (1), SLPn (2) or DLPn (3). The
  ! edges and the values v are cubics in u; with a nonreal root z of R^2 the
  ! weights w1 serve every power and the remainders at z complete them, as in
  ! edge_weights, and so do the moments.
  subroutine edge_sums(ikernel, m, tx, sxbd, dsxbd, nc, v, tgl, rfc, troot, depth, correction, w1, u, tnx, moments)
    integer, intent(in) :: ikernel, nc, depth
    integer(int64), intent(in) :: m, rfc(3,m)
    real(real64), intent(in) :: tx(3,m), sxbd(3,4,3), dsxbd(3,4,3), v(5,4,3,nc), tgl(nedge), w1(nedge,3,m)
    complex(real64), intent(in) :: troot(3,m), correction(depth,3,m)
    real(real64), intent(inout) :: u(3,nc,m)
    real(real64), intent(in), optional :: tnx(3,m), moments(4+merge(npanel_dlpn,npanel,depth==2)*depth,3,m)
    real(real64) :: tp(merge(npanel_dlpn,npanel,depth==2)), lagrange(size(tp),size(tp)), wr3, wr5
    real(real64) :: mono(0:3,4), hermite(0:7,8), s(3,0:7,3), rr(0:14,3), vm(5,0:3,3,nc), a(3), x(3), y(3), beta, r2, q(0:14)
    complex(real64) :: z, r(3), tau(3), curve(3), val(5), slope(5), n3(3), n5(3), d5(3), h, hp, k3, k5(0:1), eta
    logical :: swap, panel
    integer(int64) :: j, at, next(3)
    integer :: i, k, l, ie, ij, np

    np=size(tp)
    call gl4_monomials(mono,hermite)
    do l=1,3
      s(:,:,l)=matmul(sxbd(:,:,l),transpose(hermite(:,:4)))+matmul(dsxbd(:,:,l),transpose(hermite(:,5:)))
      rr(:,l)=0
      do i=1,7
        rr(i+1:i+7,l)=rr(i+1:i+7,l)+matmul(s(:,i,l),s(:,1:,l))
      end do
      do k=1,nc
        vm(:,:,l,k)=matmul(v(:,:,l,k),transpose(mono))
      end do
    end do
    if (present(moments)) then
      call panel_nodes(tp,lagrange)
      next=[(1+count(rfc(:l-1,:)==4,kind=int64),l=1,3)]
    end if
    a=0
    do j=1,m
      if (present(tnx)) a=tnx(:,j)
      do l=1,3
        panel=.false.
        at=l+3*(j-1)
        if (present(moments)) then
          panel=rfc(l,j)<4
          at=next(l)
          if (.not.panel) next(l)=next(l)+1
        end if
        ie=int(1+mod(at-1,3_int64))
        ij=int(1+(at-1)/3)
        swap=rfc(l,j)==4
        if (swap) swap=aimag(troot(ie,ij))/=0
        do i=1,merge(np,nedge,panel)
          if (panel) then
            z=tp(i)
          else
            z=tgl(i)
          end if
          r=0
          tau=0
          do k=7,0,-1
            tau=tau*z+r
            r=r*z+s(:,k,l)
          end do
          r=r-tx(:,j)
          ! A target on the node counts as 1e-13 away.
          r2=max(sum(real(r,real64)**2),1.0e-26_real64*sum(real(tau,real64)**2))
          if (panel) then
            wr3=sum(lagrange(:,i)*moments(5:4+np,l,j))
            if (ikernel == 3) wr5=sum(lagrange(:,i)*moments(5+np:,l,j))
          else
            wr3=w1(i,ie,ij)/(r2*sqrt(r2))
            wr5=wr3/r2
          end if
          do k=1,nc
            val=((vm(:,3,l,k)*z+vm(:,2,l,k))*z+vm(:,1,l,k))*z+vm(:,0,l,k)
            call numerators(val,r,tau,n3,n5)
            u(:,k,j)=u(:,k,j)+wr3*real(n3,real64)
            if (ikernel /= 3) cycle
            u(:,k,j)=u(:,k,j)+wr5*real(n5,real64)
          end do
        end do
        if (.not.swap) cycle
        z=troot(ie,ij)
        beta=aimag(z)
        r=0
        tau=0
        curve=0
        do i=7,0,-1
          curve=curve*z+2*tau
          tau=tau*z+r
          r=r*z+s(:,i,l)
        end do
        r=r-tx(:,j)
        ! Restore r(z).r(z)=0.
        x=real(r,real64)
        y=aimag(r)
        x=x-y*(sum(x*y)/sum(y*y))
        r=cmplx(x*sqrt(sum(y*y)/max(sum(x*x),1.0e-32_real64*sum(y*y))),y,real64)
        ! H and H' as in edge_weights
        q=0
        h=0
        hp=0
        do i=12,0,-1
          q(i)=rr(i+2,l)+2*real(z,real64)*q(i+1)-(real(z,real64)**2+beta**2)*q(i+2)
          if (i<6) q(i)=q(i)+2*sum((s(:,0,l)-tx(:,j))*s(:,i+2,l))
          hp=hp*z+h
          h=h*z+q(i)
        end do
        k3=correction(1,ie,ij)/(beta*h*sqrt(h))
        if (ikernel == 3) then
          eta=correction(1,ie,ij)/cmplx(0,2*beta,real64)
          k5(1)=eta/(beta*h*h*sqrt(h))
          k5(0)=(correction(2,ie,ij)-aimag(eta)/beta-2.5_real64*eta*hp/h)/(beta*h*h*sqrt(h))
        end if
        do k=1,nc
          val=((vm(:,3,l,k)*z+vm(:,2,l,k))*z+vm(:,1,l,k))*z+vm(:,0,l,k)
          slope=(3*vm(:,3,l,k)*z+2*vm(:,2,l,k))*z+vm(:,1,l,k)
          call numerators(val,r,tau,n3,n5,slope,curve,d5)
          u(:,k,j)=u(:,k,j)+aimag(k3*n3)
          if (ikernel == 3) u(:,k,j)=u(:,k,j)+aimag(k5(0)*n5+k5(1)*d5)
        end do
      end do
    end do

  contains
    ! The numerators over R^3 and R^5, and the slope of the latter.
    subroutine numerators(val, r, tau, n3, n5, slope, curve, d5)
      complex(real64), intent(in) :: val(5), r(3), tau(3)
      complex(real64), intent(out) :: n3(3), n5(3)
      complex(real64), intent(in), optional :: slope(5), curve(3)
      complex(real64), intent(out), optional :: d5(3)
      complex(real64) :: c(3), q(3), dq(3), ar

      c=wedge(r,tau)
      n5=0
      if (present(d5)) d5=0
      if (ikernel==1) then
        n3=-sum(r*val(:3))*c
        return
      end if
      ar=sum(a*r)
      if (ikernel==2) then
        n3=-ar*(val(1)*r-val(2)*c)
        return
      end if
      q=wedge(tau,val(:3))
      n3=ar*q+sum(a*q)*r-sum(a*c)*val(:3)-sum(a*val(:3))*c-2*ar*(val(4)*r-val(5)*c)
      n5=-6*ar*sum(r*q)*r
      if (.not.present(d5)) return
      dq=wedge(curve,val(:3))+wedge(tau,slope(:3))
      d5=-6*((sum(a*tau)*sum(r*q)+ar*(sum(tau*q)+sum(r*dq)))*r+ar*sum(r*q)*tau)
    end subroutine
    pure function wedge(u, v) result(w)
      complex(real64), intent(in) :: u(3), v(3)
      complex(real64) :: w(3)
      w=[u(2)*v(3)-u(3)*v(2),u(3)*v(1)-u(1)*v(3),u(1)*v(2)-u(2)*v(1)]
    end function
  end subroutine
end module
