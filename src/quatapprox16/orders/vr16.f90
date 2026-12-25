! Order 16: its sizes, the harmonics and translations, and the forward edge integrands that layerpot16 combines.
! The fit through the 136 VR16 nodes and the edge integrals are in quatapprox.f90.

! ======== Its sizes ========

module vr16_mod
  use, intrinsic :: iso_fortran_env, only: real64, int32
  implicit none
  public
  integer, parameter :: nterms=16, nsource=136, nmodes=(nterms+1)**2, ncoeff=153, nhigher=ncoeff-3
  integer(int32), parameter :: nfit=4*nsource
  integer, parameter :: gradient_width=2*nhigher
  integer(int32), parameter :: edge_width=3*gradient_width
  ! Real and imaginary parts of the order -l..0 harmonics of degrees 1:16.
  integer(int32), parameter :: value_width=2*(ncoeff-1)
  ! RRQ's degree-one gradients (Fx1, Fy1, Fz1) of the two packed rows.
  real(real64), parameter :: half_sqrt2_basis=sqrt(2.0_real64)/2.0_real64
  complex(real64), parameter :: linear_basis(3,2)=reshape([(0.0_real64,0.0_real64), &
       cmplx(-half_sqrt2_basis,0.0_real64,real64),cmplx(0.0_real64,half_sqrt2_basis,real64), &
       (1.0_real64,0.0_real64),(0.0_real64,0.0_real64),(0.0_real64,0.0_real64)],[3,2])
end module

! ======== GMRES ========

! One VR16 fit with a scalar or quaternion right-hand side. All matrices use Fortran column-major storage.
! Reference tables are read-only and common to all panels of the same rule.
module quaternion_gmres_mod
  use iso_c_binding, only: dp=>c_double, ci=>c_int
  implicit none
  private
  public :: quaternion_gmres_quadratic
  public :: quaternion_gmres_quadratic_slpn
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
  end interface
end module

! ======== Harmonics and translation ========

module local_expansion_translation_mod
  use, intrinsic :: iso_fortran_env, only: real64, int32, int64
  use qa16_kernels_mod, only: qa16_translate, qa16_omegasdlp
  use vr16_mod, only: nterms, nsource, ncoeff, nmodes
  implicit none
  private
  public :: qa16_lap3ddlp_translate_r64, qa16_lap3dslp_translate_r64
  public :: harmonic_recurrence, solid_harmonics  ! for qa_solid_harmonics_r64
  public :: qa16_lap3ddlpn_translate_r64, qa16_omegasdlp_r64
  public :: translate_batched  ! Used by the edge projection, not public in quatapprox.

  ! The harmonic axes of the global axes x, y, z: harmonics take x([2,3,1]).
  integer, parameter :: harmonic_axis(3)=[3,1,2]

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

  ! DLP part of rrq-master's sdlploclocmatmodifiednpri and loclocprecomp.
  subroutine qa16_lap3ddlp_translate_r64(m, tx, a, at)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(3,m), a(4,nsource)
    complex(real64), intent(out) :: at(4,ncoeff,m)

    if (m <= 0) return
    ! Forming factor*coefficient before multiplying by a harmonic changes
    ! the intermediate range. Preserve the direct order for extreme inputs.
    if (m == 1 .or. maxval(abs(a)) > sqrt(huge(1.0_real64)) .or. &
        any(a /= 0.0_real64 .and. abs(a) < sqrt(tiny(1.0_real64)))) then
      call translate_direct(m,tx,a,at,.false.,.false.)
      return
    end if
    if (qa16_translate(m,tx,a,at,0,0) == 0) return
    call translate_batched(m,tx,a,at,.false.,.false.)
  end subroutine

  ! SLP part of rrq-master's sdlploclocmatmodifiednpri, with slprationp's
  ! ratios: the DLP translation with (l-1)!(n-l)!/n! in place of
  ! (l-2)!(n-l)!/(n-1)!, and the degree-zero row at(:,1,:) = J*a at the target.
  subroutine qa16_lap3dslp_translate_r64(m, tx, a, at)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(3,m), a(4,nsource)
    complex(real64), intent(out) :: at(4,ncoeff,m)

    if (m <= 0) return
    if (m == 1 .or. maxval(abs(a)) > sqrt(huge(1.0_real64)) .or. &
        any(a /= 0.0_real64 .and. abs(a) < sqrt(tiny(1.0_real64)))) then
      call translate_direct(m,tx,a,at,.true.,.false.)
      return
    end if
    if (qa16_translate(m,tx,a,at,1,0) == 0) return
    call translate_batched(m,tx,a,at,.true.,.false.)
  end subroutine

  ! After rrq-master's loclocmatgradmodifiednp: the DLP translation and its
  ! target gradient. at(:,:,0,:) is qa16_lap3ddlp_translate_r64's at and
  ! at(:,:,c,:) its derivative in tx(c): loclocprecomp's factors on the
  ! gradients of the displacement harmonics (rrq-master's Ynjmkrnjgradf).
  subroutine qa16_lap3ddlpn_translate_r64(m, tx, a, at)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(3,m), a(4,nsource)
    complex(real64), intent(out) :: at(4,ncoeff,0:3,m)

    if (m <= 0) return
    if (m == 1 .or. maxval(abs(a)) > sqrt(huge(1.0_real64)) .or. &
        any(a /= 0.0_real64 .and. abs(a) < sqrt(tiny(1.0_real64)))) then
      call translate_direct(m,tx,a,at,.false.,.true.)
      return
    end if
    if (qa16_translate(m,tx,a,at,0,1) == 0) return
    call translate_batched(m,tx,a,at,.false.,.true.)
  end subroutine

  ! After RRQ's qao_omegasdlp_r64, for the correction rows: the transpose of the
  ! translation. moments(:,:,j) are target j's moments of its translated
  ! coefficients (RRQ's Ialpha, or Ichi with slp, from
  ! qa16_build_tc_chialpha_r64): the target's value is the sum over components
  ! c and rows of Re(at(c,row,j))*Re(moments(c,row,j))+Im(at)*Im(moments).
  ! omega(j,k,c) is then its derivative in a(c,k) for the translation of
  ! qa16_lap3ddlp_translate_r64, and with slp qa16_lap3dslp_translate_r64.
  ! With gradient, for qa16_lap3ddlpn_translate_r64's at(:,:,0:3,j), moments
  ! are the four sets (4,ncoeff,0:3,m) of the DLP gradient's moments and
  ! omega(m,nsource,4,3): component c of the target gradient pairs at(:,:,0,j)
  ! with moments(:,:,c,j) and at(:,:,c,j) with moments(:,:,0,j). This is
  ! translate_direct's map applied transposed, with the targets innermost. It
  ! acts on each component alone, so the moments of a product of the
  ! translated coefficients with a quaternion on the left are those of omega
  ! times it on the right.
  subroutine qa16_omegasdlp_r64(m, tx, moments, omega, slp, gradient)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(3,m)
    complex(real64), intent(in) :: moments(4,ncoeff,*)
    real(real64), intent(out) :: omega(m,nsource,4,*)
    logical, intent(in), optional :: slp, gradient
    ! coeff(2:4,:)=-coeff(2:4,:) in the translations.
    real(real64), parameter :: component_sign(4)=[1.0_real64,-1.0_real64,-1.0_real64,-1.0_real64]
    real(real64) :: legendre_first(0:nterms,0:nterms), legendre_second(0:nterms,0:nterms)
    real(real64), allocatable :: factors(:,:,:), harmonic_real(:,:,:,:), harmonic_imag(:,:,:,:)
    real(real64), allocatable :: moment_real(:,:,:,:), moment_imag(:,:,:,:), entry_real(:), entry_imag(:)
    complex(real64) :: harmonics(0:nterms,-nterms:nterms), gradients(3,0:nterms,-nterms:nterms), harmonic
    real(real64) :: factor, conjugate_sign
    integer(int64) :: t
    integer :: l, k, n, p, q, row, col, degree, c, s, first_degree, slots, o, pair, hs, ms
    logical :: is_slp, is_gradient

    if (m <= 0) return
    is_slp=.false.
    if (present(slp)) is_slp=slp
    is_gradient=.false.
    if (present(gradient)) is_gradient=gradient
    if (qa16_omegasdlp(m,tx,moments,omega,merge(1,0,is_slp),merge(1,0,is_gradient)) == 0) return
    first_degree=merge(0,1,is_slp)
    slots=merge(4,1,is_gradient)
    allocate(factors(ncoeff,nsource,2),harmonic_real(m,0:nterms,0:nterms,slots), &
         harmonic_imag(m,0:nterms,0:nterms,slots), &
         moment_real(m,4,ncoeff,slots),moment_imag(m,4,ncoeff,slots),entry_real(m),entry_imag(m))
    call harmonic_recurrence(legendre_first,legendre_second)
    call locloc_tables(factors,is_slp)
    ! The harmonics of nonnegative order, and the moments, with the targets
    ! first; negative orders are conjugates, for the derivatives too.
    do t=1,m
      if (is_gradient) then
        call solid_harmonics(-tx([2,3,1],t),legendre_first,legendre_second,harmonics,gradients)
      else
        call solid_harmonics(-tx([2,3,1],t),legendre_first,legendre_second,harmonics)
      end if
      do s=1,slots
        do degree=0,nterms
          do p=0,degree
            harmonic=harmonics(degree,p)
            if (s > 1) harmonic=-gradients(harmonic_axis(s-1),degree,p)
            harmonic_real(t,degree,p,s)=real(harmonic,real64)
            harmonic_imag(t,degree,p,s)=aimag(harmonic)
          end do
        end do
        do row=1,ncoeff
          moment_real(t,:,row,s)=real(moments(:,row,slots*(t-1)+s),real64)
          moment_imag(t,:,row,s)=aimag(moments(:,row,slots*(t-1)+s))
        end do
      end do
    end do
    ! translate_direct's map: Re(at(c,row))=sum map(2*row-1,k)*J(c)*a(c,k) and
    ! Im(at(c,row))=sum map(2*row,k)*J(c)*a(c,k).
    omega(:,:,:,1:merge(3,1,is_gradient))=0.0_real64
    do o=1,merge(3,1,is_gradient)
      do pair=1,merge(2,1,is_gradient)
        ! Harmonic set hs with moment set ms: (1,1), or (1,o+1) and (o+1,1).
        hs=merge(o+1,1,is_gradient .and. pair == 2)
        ms=merge(o+1,1,is_gradient .and. pair == 1)
        row=first_degree
        do l=first_degree,nterms
          do k=-l,0
            row=row+1
            do n=l,nterms
              degree=n-l
              do p=1,min(n,degree+k)
                col=n*(n-1)/2+p
                factor=factors(row,col,1)
                entry_real=factor*harmonic_real(:,degree,p-k,hs)
                entry_imag=factor*harmonic_imag(:,degree,p-k,hs)
                do c=1,4
                  if (k /= 0) then
                    omega(:,col,c,o)=omega(:,col,c,o)+component_sign(c)* &
                         (entry_imag*moment_real(:,c,row,ms)+entry_real*moment_imag(:,c,row,ms))
                  else
                    ! Physical order-zero edge moments are real.
                    omega(:,col,c,o)=omega(:,col,c,o)+component_sign(c)*entry_imag*moment_real(:,c,row,ms)
                  end if
                end do
              end do
              if (k == 0) cycle
              do p=max(1,-degree-k),min(n,degree-k)
                col=n*(n-1)/2+p
                q=p+k
                ! factors*conjg(harmonics(degree,q)), harmonics(degree,-q) being
                ! the conjugate of harmonics(degree,q).
                conjugate_sign=merge(-1.0_real64,1.0_real64,q >= 0)
                factor=factors(row,col,2)
                entry_real=factor*harmonic_real(:,degree,abs(q),hs)
                entry_imag=(conjugate_sign*factor)*harmonic_imag(:,degree,abs(q),hs)
                do c=1,4
                  omega(:,col,c,o)=omega(:,col,c,o)-component_sign(c)* &
                       (entry_imag*moment_real(:,c,row,ms)+entry_real*moment_imag(:,c,row,ms))
                end do
              end do
            end do
          end do
        end do
      end do
    end do
  end subroutine

  ! The DLP rows are degrees 1:16 and use displacement harmonics of degree at
  ! most 15; slp adds the degree-zero row, which uses degree 16. With gradient
  ! each target takes four columns of at, the translation and its derivatives
  ! in tx(1:3): the same weights on the harmonics' derivatives.
  ! For edge projection, modes holds the displacement harmonics of each pass.
  ! With modes(144,m,passes), at has 144 + m*passes columns. The first 144
  ! hold degree 5:16 weights, followed by the low degrees for each pass.
  subroutine translate_batched(m, tx, a, at, slp, gradient, modes)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(3,m), a(4,nsource)
    complex(real64), intent(out) :: at(4,ncoeff,*)
    logical, intent(in) :: slp, gradient
    real(real64), optional, intent(out) :: modes(:,:,:)
    integer(int32), parameter :: rows=4*ncoeff, real_modes=nsource
    integer(int64), parameter :: chunk_size=64_int64
    real(real64) :: legendre_first(0:nterms,0:nterms), legendre_second(0:nterms,0:nterms)
    real(real64), allocatable :: factors(:,:,:), real_weights(:,:), imag_weights(:,:)
    real(real64), allocatable :: harmonic_real(:,:), harmonic_imag(:,:), shifted_real(:,:), shifted_imag(:,:)
    real(real64) :: coeff(4,nsource), value(4)
    complex(real64) :: harmonics(0:nterms,-nterms:nterms), gradients(3,0:nterms,-nterms:nterms), harmonic
    integer(int64) :: t, chunk_start, chunk_count, column, columns
    integer :: l, k, n, p, row, col, degree, q, c, real_mode, imag_mode, lo, width, maxdegree, first_degree
    integer :: slots, s, last_degree, pass, passes, nr, ni, offset
    integer(int64) :: dest
    integer(int32) :: imag_modes

    first_degree=merge(0,1,slp)
    slots=merge(4,1,gradient)
    imag_modes=int((nterms-first_degree)*(nterms-first_degree+1)/2,int32)
    allocate(factors(ncoeff,nsource,2),real_weights(rows,imag_modes),imag_weights(rows,real_modes))
    columns=slots*min(m,chunk_size)
    allocate(harmonic_real(real_modes,columns),harmonic_imag(imag_modes,columns), &
             shifted_real(rows,columns),shifted_imag(rows,columns))
    call harmonic_recurrence(legendre_first,legendre_second)
    call locloc_tables(factors,slp)
    coeff=a
    coeff(2:4,:)=-coeff(2:4,:)
    ! Contract the fixed density into real harmonic weights once per call.
    ! Negative-order harmonics are conjugates without an additional phase.
    ! Re(at) uses imaginary harmonics, while Im(at) uses real harmonics.
    ! This encodes i*conjg(D*(J*a)), with J=diag(1,-1,-1,-1).
    real_weights=0.0_real64
    imag_weights=0.0_real64
    row=first_degree
    do l=first_degree,nterms
      do k=-l,0
        row=row+1
        do n=l,nterms
          degree=n-l
          do p=1,min(n,degree+k)
            col=n*(n-1)/2+p
            q=p-k
            real_mode=degree*(degree+1)/2+q+1
            imag_mode=degree*(degree-1)/2+q
            value=factors(row,col,1)*coeff(:,col)
            do c=1,4
              real_weights(4*(row-1)+c,imag_mode)=real_weights(4*(row-1)+c,imag_mode)+value(c)
              if (k /= 0) imag_weights(4*(row-1)+c,real_mode)=imag_weights(4*(row-1)+c,real_mode)+value(c)
            end do
          end do
          if (k == 0) cycle  ! Physical order-zero edge moments are real.
          do p=max(1,-degree-k),min(n,degree-k)
            col=n*(n-1)/2+p
            q=p+k
            real_mode=degree*(degree+1)/2+abs(q)+1
            imag_mode=degree*(degree-1)/2+abs(q)
            value=factors(row,col,2)*coeff(:,col)
            do c=1,4
              if (q /= 0) real_weights(4*(row-1)+c,imag_mode)= &
                   real_weights(4*(row-1)+c,imag_mode)+sign(1,q)*value(c)
              imag_weights(4*(row-1)+c,real_mode)=imag_weights(4*(row-1)+c,real_mode)-value(c)
            end do
          end do
        end do
      end do
    end do
    last_degree=nterms
    passes=1
    offset=0
    if (present(modes)) then
      passes=size(modes,3)
      last_degree=4
      offset=(nterms-last_degree)**2
      if (gradient.or.size(modes,1)/=offset.or.size(modes,2)/=m.or.passes<1.or.passes>3.or.(slp.and.passes>1)) &
        error stop 'quatapprox16: invalid edge translation dimensions'
      lo=(last_degree+1)*(last_degree+2)/2+1
      ! Re(H) multiplies the imaginary rows and Im(H) the real rows.
      at(:,:,:offset)=0
      do degree=0,nterms-last_degree-1
        nr=degree*(degree+1)/2+1
        ni=degree*(degree-1)/2+1
        do p=0,degree
          do row=lo,(nterms-degree+1)*(nterms-degree+2)/2
            k=4*(row-1)+1
            at(:,row,degree**2+p+1)=cmplx(0.0_real64,imag_weights(k:k+3,nr+p),real64)
            if (p>0) at(:,row,degree**2+degree+p+1)=real_weights(k:k+3,ni+p-1)
          end do
        end do
      end do
    end if
    ! Bound temporary storage and evaluate by output degree. A degree-l
    ! output uses displacement harmonics of degree at most 16-l.
    do chunk_start=1,m,chunk_size
      chunk_count=min(chunk_size,m-chunk_start+1)
      columns=slots*chunk_count
      do t=1,chunk_count
        if (gradient) then
          call solid_harmonics(-tx([2,3,1],chunk_start+t-1),legendre_first,legendre_second,harmonics,gradients)
        else
          call solid_harmonics(-tx([2,3,1],chunk_start+t-1),legendre_first,legendre_second,harmonics)
        end if
        do s=0,slots-1
          column=slots*(t-1)+s+1
          do degree=0,nterms-first_degree
            do p=0,degree
              ! tx(s) is minus the harmonic coordinate harmonic_axis(s).
              harmonic=harmonics(degree,p)
              if (s > 0) harmonic=-gradients(harmonic_axis(s),degree,p)
              if (degree < nterms) harmonic_real(degree*(degree+1)/2+p+1,column)=real(harmonic,real64)
              if (p > 0) harmonic_imag(degree*(degree-1)/2+p,column)=aimag(harmonic)
            end do
          end do
        end do
      end do
      do pass=1,passes
        ! Pass p weights displacement degree d by (d+p)!/d!, for p=0,1,2.
        if (present(modes)) then
          do degree=0,nterms-first_degree
            nr=degree*(degree+1)/2+1
            ni=degree*(degree-1)/2+1
            if (pass>1) then
              harmonic_real(nr:nr+degree,:columns)=harmonic_real(nr:nr+degree,:columns)*(degree+pass-1)
              harmonic_imag(ni:ni+degree-1,:columns)=harmonic_imag(ni:ni+degree-1,:columns)*(degree+pass-1)
            end if
            if (degree>=nterms-last_degree) cycle
            modes(degree**2+1:degree**2+degree+1,chunk_start:chunk_start+columns-1,pass)=harmonic_real(nr:nr+degree,:columns)
            modes(degree**2+degree+2:(degree+1)**2,chunk_start:chunk_start+columns-1,pass)=harmonic_imag(ni:ni+degree-1,:columns)
          end do
        end if
        dest=offset+(pass-1)*m+slots*(chunk_start-1)
        shifted_real=0.0_real64
        shifted_imag=0.0_real64
        do l=first_degree,last_degree
          lo=4*l*(l+1)/2+1
          width=4*(l+1)
          maxdegree=nterms-l
          if (l < nterms) call translation_product(int(width,int32),int(maxdegree*(maxdegree+1)/2,int32), &
               real_weights(lo,1),harmonic_imag,imag_modes,shifted_real(lo,1))
          ! The order-zero row of degree zero is real.
          if (l > 0) call translation_product(int(4*l,int32),int((maxdegree+1)*(maxdegree+2)/2,int32), &
               imag_weights(lo,1),harmonic_real,real_modes,shifted_imag(lo,1))
        end do
        do column=1,columns
          do row=1,ncoeff
            do c=1,4
              at(c,row,dest+column)= &
                   cmplx(shifted_real(4*(row-1)+c,column),shifted_imag(4*(row-1)+c,column),real64)
            end do
          end do
        end do
      end do
    end do

  contains

    subroutine translation_product(width,inner,weights,harmonics,leading,shifted)
      integer(int32), intent(in) :: width,inner,leading
      real(real64), intent(in) :: weights(rows,*),harmonics(leading,*)
      real(real64), intent(inout) :: shifted(rows,*)

      call dgemm('N','N',width,int(columns,int32),inner,1.0_real64,weights,rows,harmonics,leading,0.0_real64,shifted,rows)
    end subroutine
  end subroutine

  ! The direct map avoids batch preparation for one target and premature
  ! coefficient overflow/underflow for extreme input magnitudes.
  subroutine translate_direct(m, tx, a, at, slp, gradient)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(3,m), a(4,nsource)
    complex(real64), intent(out) :: at(4,ncoeff,*)
    logical, intent(in) :: slp, gradient
    integer(int32), parameter :: rows=2*ncoeff, cols=nsource
    real(real64) :: legendre_first(0:nterms,0:nterms), legendre_second(0:nterms,0:nterms)
    real(real64), allocatable :: factors(:,:,:), map(:,:)
    real(real64) :: coeff(nsource,4), shifted(rows,4)
    complex(real64) :: harmonics(0:nterms,-nterms:nterms), gradients(3,0:nterms,-nterms:nterms), entry
    integer(int64) :: t
    integer :: l, k, n, p, row, col, degree, first_degree, slots, s

    if (m <= 0) return
    allocate(factors(ncoeff,nsource,2),map(rows,nsource))
    call harmonic_recurrence(legendre_first,legendre_second)
    call locloc_tables(factors,slp)
    coeff=transpose(a)
    coeff(:,2:4)=-coeff(:,2:4)
    ! RRQ's DLP omits the degree-zero row.
    first_degree=merge(0,1,slp)
    slots=merge(4,1,gradient)
    do t=1,m
      ! Legacy Q is the negative target displacement in harmonic-axis order.
      if (gradient) then
        call solid_harmonics(-tx([2,3,1],t),legendre_first,legendre_second,harmonics,gradients)
      else
        call solid_harmonics(-tx([2,3,1],t),legendre_first,legendre_second,harmonics)
      end if
      do s=0,slots-1
        ! The derivative in tx(s), as translate_batched.
        if (s > 0) then
          do degree=0,nterms
            harmonics(degree,-degree:degree)=-gradients(harmonic_axis(s),degree,-degree:degree)
          end do
        end if
        map=0.0_real64
        row=first_degree
        do l=first_degree,nterms
          do k=-l,0
            row=row+1
            do n=l,nterms
              degree=n-l
              do p=1,min(n,degree+k)
                col=n*(n-1)/2+p
                entry=factors(row,col,1)*harmonics(degree,p-k)
                ! Encode i*conjg(D) so Re(conjg(at)*Ialpha) gives Im(D*Ialpha).
                map(2*row-1,col)=aimag(entry)
                if (k /= 0) map(2*row,col)=real(entry,real64)
              end do
              if (k == 0) cycle  ! Physical order-zero edge moments are real.
              do p=max(1,-degree-k),min(n,degree-k)
                col=n*(n-1)/2+p
                entry=factors(row,col,2)*conjg(harmonics(degree,p+k))
                map(2*row-1,col)=map(2*row-1,col)-aimag(entry)
                map(2*row,col)=map(2*row,col)-real(entry,real64)
              end do
            end do
          end do
        end do
        call dgemm('N','N',rows,4_int32,cols,1.0_real64,map,rows,coeff,cols,0.0_real64,shifted,rows)
        at(:,:,slots*(t-1)+s+1)=transpose(cmplx(shifted(1:rows:2,:),shifted(2:rows:2,:),real64))
      end do
    end do
  end subroutine

  ! loclocprecomp's factors with the t-integral ratio of the edge moments:
  ! (l-2)!(n-l)!/(n-1)! for the DLP (Ialpha) rows of degree l>1, and with slp
  ! (l-1)!(n-l)!/n! for the SLP (Ichi) rows of degree l>0, as slprationp.
  subroutine locloc_tables(factors, slp)
    real(real64), intent(out) :: factors(ncoeff,nsource,2)
    logical, intent(in) :: slp
    real(real64) :: factorial(0:2*nterms), sqrt_factorial(0:2*nterms), anm(0:nterms,-nterms:nterms)
    real(real64) :: ratio
    integer :: n, p, l, k, q, row, col, degree, branch, parity, first_degree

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
    first_degree=merge(0,1,slp)
    row=first_degree
    do l=first_degree,nterms
      do k=-l,0
        row=row+1
        do n=l,nterms
          degree=n-l
          ratio=1.0_real64
          if (slp .and. l > 0) ratio=factorial(l-1)*factorial(degree)/factorial(n)
          if (.not.slp .and. l > 1) ratio=factorial(l-2)*factorial(degree)/factorial(n-1)
          do p=1,n
            col=n*(n-1)/2+p
            do branch=1,2
              q=k
              if (branch == 2) q=-k
              if (abs(p-q) > degree) cycle
              parity=(p-abs(p-q)-abs(q))/2+n+l
              factors(row,col,branch)=(-1.0_real64)**parity*anm(degree,p-q)*anm(l,q)/anm(n,p)*ratio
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

  ! Regular solid harmonics in harmonic-axis order. Differentiate the same
  ! Cartesian recurrence when a basis gradient is requested.
  subroutine solid_harmonics(x, first, second, harmonics, gradients)
    real(real64), intent(in) :: x(3), first(0:nterms,0:nterms), second(0:nterms,0:nterms)
    complex(real64), intent(out) :: harmonics(0:nterms,-nterms:nterms)
    complex(real64), intent(out), optional :: gradients(3,0:nterms,-nterms:nterms)
    complex(real64), parameter :: dxy(3)=[(1.0_real64,0.0_real64),(0.0_real64,1.0_real64),(0.0_real64,0.0_real64)]
    real(real64), parameter :: dz(3)=[0.0_real64,0.0_real64,1.0_real64]
    complex(real64) :: xy
    real(real64) :: radius2
    integer :: n, p

    radius2=dot_product(x,x)
    xy=cmplx(x(1),x(2),real64)
    harmonics(0,0)=1.0_real64
    if (present(gradients)) gradients(:,0,0)=0.0_real64
    do p=0,nterms
      if (p > 0) then
        harmonics(p,p)=-first(p,p)*xy*harmonics(p-1,p-1)
        if (present(gradients)) gradients(:,p,p)=-first(p,p)*(xy*gradients(:,p-1,p-1)+dxy*harmonics(p-1,p-1))
      end if
      if (p < nterms) then
        harmonics(p+1,p)=first(p+1,p)*x(3)*harmonics(p,p)
        if (present(gradients)) gradients(:,p+1,p)=first(p+1,p)*(x(3)*gradients(:,p,p)+dz*harmonics(p,p))
      end if
      do n=p+2,nterms
        harmonics(n,p)=first(n,p)*x(3)*harmonics(n-1,p)-second(n,p)*radius2*harmonics(n-2,p)
        if (present(gradients)) gradients(:,n,p)=first(n,p)*(x(3)*gradients(:,n-1,p)+dz*harmonics(n-1,p)) &
                            -second(n,p)*(radius2*gradients(:,n-2,p)+2.0_real64*x*harmonics(n-2,p))
      end do
      if (p > 0) then
        harmonics(p:nterms,-p)=conjg(harmonics(p:nterms,p))
        if (present(gradients)) gradients(:,p:nterms,-p)=conjg(gradients(:,p:nterms,p))
      end if
    end do
  end subroutine

end module

! ======== The edges ========

module quaternion_edge_integrands_mod
  use, intrinsic :: iso_fortran_env, only: real64, int32, int64
  use local_expansion_translation_mod, only: translate_batched
  use, intrinsic :: iso_c_binding, only: c_int, c_int32_t, c_int64_t, c_double
  use qa16_kernels_mod
  use vr16_mod
  implicit none
  private
  ! Called by layerpot16 only.
  public :: qa16_lap3ddlp_edge_integrand_r64, qa16_lap3dslp_edge_integrand_r64, qa16_lap3ddlpn_edge_integrand_r64
  public :: qa16_lap3ddlp_translate_edge_integrand_r64, qa16_lap3ddlpn_translate_edge_integrand_r64
  public :: qa16_lap3dslp_translate_edge_integrand_r64, qa16_lap3dslpn_translate_edge_integrand_r64
  ! Called by nobody at present, and only apple_arm64 has their kernels: info is nonzero elsewhere.
  public :: qa16_sto3ddlpn_translate_edge_integrand_r64, qa16_sto3ddlpn_edge_translate_r64
  ! For quatapprox.f90.
  public :: contract_direct_field_transposed, edge_harmonic_product, edge_moments
  public :: qa16_lap_line_integrand, qa16_slpn_line, qa16_dlp_line_derivatives

  ! Supplied gradients use the regular solid-harmonic normalization and axis
  ! convention of qa16_solid_harmonics_r64, including its real order-zero modes.
  ! With g1(nbd,0:3,m), g3(nbd,0:3,m) and g_asvestas(0:3,m) it gives all four
  ! quaternion components (edge_integrand_packed0123).
  interface qa16_lap3ddlp_edge_integrand_r64
    module procedure edge_integrand_packed, edge_integrand_packed0123
  end interface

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

    ! The three line integrands are plain C on every machine (portable/edges_vr16.c). Nonzero for a bad size or no memory.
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
    if (qa16_dlp_translate_edge(m,tx,nbd,sxbd,dsxbd,edge_basis,a,g1,g3,g_asvestas,translation_work,f0) == 0) return
    call edge_integrand_packed(m,tx,nbd,sxbd,dsxbd,edge_basis,translation_work,g1,g3,g_asvestas,f0,a)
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
    if (qa16_dlpn_translate_edge(m,tx,nbd,sxbd,dsxbd,edge_basis,a,g1,g3,g5,g_asvestas,translation_work,f0, &
         ssq_id,ssq_weights,ssq_linear,ssq_sum) == 0) return
    block
      real(real64), allocatable :: field(:,:,:)
      allocate(field(nbd,3,m))
      call qa16_lap3ddlpn_edge_integrand_r64(m,tx,nbd,sxbd,dsxbd,edge_basis,g1=g1,g3=g3,g5=g5,g_asvestas=g_asvestas, &
           f0=field,ssq_id=ssq_id,ssq_weights=ssq_weights,ssq_linear=ssq_linear,ssq_sum=ssq_sum,density=a)
      if (present(f0)) f0=field
    end block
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
    if (qa16_slpn_translate_edge(m,tx,nbd,sxbd,dsxbd,edge_basis,a,g1,g3,g_asvestas,translation_work,f0) == 0) return
    block
      real(real64), allocatable :: field(:,:,:), linear(:,:,:)
      allocate(field(nbd,4,m),linear(3,0:3,m))
      call contract_harmonic_field(m,nbd,edge_basis,field=field,fields=4,tx=tx,density=a,order=0,linear=linear,gas=g_asvestas)
      if (present(f0)) f0=field
      call four_field_integrands(m,tx,nbd,sxbd,dsxbd,field,linear,g1,g3)
    end block
  end subroutine

  ! The integrands of the four quaternion components from the four independent fields f0=(a,b,c,d) of the edge nodes:
  ! g1 = t.L_p/R and g3 = b.F_p/R^3 with r=y-x, t=dy, b=(r r^T-|r|^2 I) t, and F_p = (a,b,c), (d,-c,b), (c,d,-a), (-b,a,d).
  subroutine four_field_integrands(m, tx, nbd, sxbd, dsxbd, field, linear, g1, g3)
    integer(int64), intent(in) :: m, nbd
    real(real64), intent(in) :: tx(3,m), sxbd(3,nbd), dsxbd(3,nbd), field(nbd,4,m), linear(3,0:3,m)
    real(real64), intent(out) :: g1(nbd,0:3,m), g3(nbd,0:3,m)
    real(real64) :: r(3), tangent(3), b(3), rinv
    integer(int64) :: i, j

    if (qa16_field_integrands(m,nbd,4_int64,tx,sxbd,dsxbd,field,linear,g1,g3) == 0) return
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
    if (qa16_slp_translate_edge(m,tx,nbd,sxbd,dsxbd,edge_basis,edge_values,d,g, &
         g1,g3,g_asvestas,translation_work,f0) == 0) return
    block
      real(real64), allocatable :: d1(:,:), d3(:,:), gas(:)
      allocate(d1(nbd,m),d3(nbd,m),gas(m))
      call qa16_lap3ddlp_translate_edge_integrand_r64(m,tx,nbd,sxbd,dsxbd,edge_basis,g,g1,g3,g_asvestas,translation_work,f0)
      call qa16_lap3dslp_edge_integrand_r64(m,tx,nbd,sxbd,dsxbd,edge_basis,edge_values,translation_work,d1,d3,gas,f0,d)
      g1=g1+d1
      g3=g3+d3
      g_asvestas=g_asvestas+gas
    end block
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
      ! A tuned contraction declines extreme input ranges, which keep the direct path below.
      if (nbd > 0) then
        if (qa16_edge_fields(m,tx,nbd,sxbd,dsxbd,edge_basis,at,linear,g1,g3,1_int64,f0=f0) == 0) return
      end if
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

    if (nbd == 0) return
    if (qa16_field_integrands(m,nbd,1_int64,tx,sxbd,dsxbd,field,linear,g1,g3) == 0) return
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
    if (nbd == 0) return
    if (qa16_edge_fields(m,tx,nbd,sxbd,dsxbd,edge_basis,at,linear,g1,g3,4_int64,f0=f0) == 0) return
    ! The left products keep the magnitudes, so the batch takes one path, as
    ! edge_integrand_packed's.
    if (.not.needs_direct_field(m,nbd,at,edge_basis)) then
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
      call contract_direct_field(4*count,nbd,edge_basis,products,field)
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
  contains
    subroutine project_four(projected)
      real(real64), intent(out) :: projected(nbd,4,count)
      call contract_harmonic_field(count,nbd,edge_basis,at(1,1,chunk_start),projected,4)
      call four_field_integrands(count,tx(1,chunk_start),nbd,sxbd,dsxbd,projected,linear(1,0,chunk_start), &
           g1(1,0,chunk_start),g3(1,0,chunk_start))
    end subroutine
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
      ! The DLP's tuned contraction, with the value product and the SLP edge terms.
      if (nbd > 0 .and. .not.present(dlp_f0)) then
        if (qa16_edge_fields(m,tx,nbd,sxbd,dsxbd,edge_basis,at,linear,g1,g3,1_int64,edge_values,constant) == 0) return
      end if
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

    if (nbd == 0) return
    if (qa16_field_integrands(m,nbd,1_int64,tx,sxbd,dsxbd,field,linear,g1,g3,phi,constant) == 0) return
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
    ! The four coefficient sets of each target through the DLP's tuned contraction.
    if (present(at).and..not.present(ssq_sum)) then
      if (qa16_edge_fields(m,tx,nbd,sxbd,dsxbd,edge_basis,at,linear,g1,g3,1_int64,g5=g5,f0=f0) == 0) return
    end if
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
      if (qa16_field_integrands(count,nbd,4_int64,tx(1,chunk_start),sxbd,dsxbd,field,linear(1,0,chunk_start), &
           g1(1,1,chunk_start),g3(1,1,chunk_start),g5=g5(1,1,chunk_start),f0=f0(1,1,chunk_start)) == 0) cycle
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
    end do
  end subroutine

  ! H^T times the three field weights. Differentiating degrees 2:16 uses
  ! the 255 real harmonic modes of degrees 1:15.
  subroutine edge_harmonic_product(m, nbd, edge_basis, weights, product)
    integer(int64), intent(in) :: m, nbd
    real(real64), intent(in) :: edge_basis(nbd,edge_width), weights(nbd,3,m)
    real(real64), allocatable, intent(out) :: product(:,:,:)
    integer(int32), parameter :: width=nterms*nterms-1
    real(real64), allocatable :: harmonics(:,:)
    real(real64) :: axial
    integer :: n, p, source, column

    allocate(product(width,3,m))
    if (nbd == 0) then
      product=0
      return
    end if
    allocate(harmonics(nbd,width))
    if (qa16_edge_harmonics(nbd,edge_basis,harmonics) /= 0) then
      ! d/dx h(n,p) = sqrt((n-p)(n+p)) h(n-1,p) gives them back from the gradients.
      do n=2,nterms
        do p=0,n-1
          source=n*(n+1)/2+n-p-2
          column=(n-1)**2+max(0,2*p-1)
          axial=sqrt(real((n-p)*(n+p),real64))
          harmonics(:,column)=edge_basis(:,source)/axial
          if (p > 0) harmonics(:,column+1)=edge_basis(:,nhigher+source)/axial
        end do
      end do
    end if
    call dgemm('T','N',width,int(3*m,int32),int(nbd,int32),1.0_real64,harmonics,int(nbd,int32), &
               weights,int(nbd,int32),0.0_real64,product,width)
  end subroutine

  ! The moments of rows 4:ncoeff from the products P(h,c) = sum over the edge nodes of w_c times the real harmonics of
  ! degrees 1:15 (edge_harmonic_product). A gradient of degree n is lowered to degree n-1 as in qa_fit_trace3, which gives
  ! T(b,c) = sum w_c d/dx_b h, and the field q0*f+qv x f of a coefficient q against the basis gradient f takes
  ! trace T and its antisymmetric part.
  subroutine edge_moments(ncol, product, moments)
    integer(int64), intent(in) :: ncol
    real(real64), intent(in) :: product(nterms*nterms-1,3,ncol)
    complex(real64), intent(inout) :: moments(4,ncoeff,ncol)
    complex(real64) :: P(3,-1:nterms+1), T(3,3)
    real(real64) :: up, down
    integer(int64) :: j
    integer :: n, k, row, base

    if (qa16_dlp_edge_moments(ncol,product,moments) == 0) return
    do j=1,ncol
      do n=2,nterms
        P=0
        base=(n-1)**2
        P(:,0)=product(base,:,j)
        do k=1,n-1
          P(:,k)=cmplx(product(base+2*k-1,:,j),product(base+2*k,:,j),real64)
        end do
        P(:,-1)=-conjg(P(:,1))
        do k=0,n
          row=n*(n+1)/2+n-k+1
          up=0.5_real64*sqrt(real((n-k)*(n-k-1),real64))
          down=0.5_real64*sqrt(real((n+k)*(n+k-1),real64))
          T(1,:)=sqrt(real((n-k)*(n+k),real64))*P(:,k)
          T(2,:)=up*P(:,k+1)-down*P(:,k-1)
          T(3,:)=(0.0_real64,1.0_real64)*(up*P(:,k+1)+down*P(:,k-1))
          moments(:,row,j)=[T(1,1)+T(2,2)+T(3,3),T(2,3)-T(3,2),T(3,1)-T(1,3),T(1,2)-T(2,1)]
        end do
      end do
    end do
  end subroutine

  ! Return H_line a and (J+J^T)a for local normal a. Keep the angular Hessian separate.
  subroutine qa16_sto3ddlpn_translate_edge_integrand_r64(m,tx,normal,nbd,edge_basis,fit,la,mu,omega,gradomega, &
                                                        line,gas,trace,sym_jac_a,info)
    integer(int64), intent(in) :: m,nbd
    real(real64), intent(in) :: tx(3,m),normal(3,m),edge_basis(nbd,edge_width),fit(5,136,4)
    real(real64), intent(in) :: la(3,0:9,m),mu(3,0:9,nbd,m),omega(m),gradomega(3,m)
    real(real64), intent(out) :: line(3,m),gas(0:9,m),trace(m),sym_jac_a(3,m)
    integer, intent(out) :: info

    info=qa16_sto_dlpn_translate_edge(m,tx,normal,nbd,edge_basis,fit,la,mu,omega,gradomega,line,gas,trace,sym_jac_a)
  end subroutine qa16_sto3ddlpn_translate_edge_integrand_r64

  ! Project the six corrected second derivatives onto the local target normal
  ! before the harmonic product. Keep the value and all three first derivatives.
  subroutine qa16_sto3ddlpn_edge_translate_r64(m,tx,normal,nbd,edge_basis,la,mu,omega,gradomega,hessomega, &
                                              moments,gradient_moments,info)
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
      info=qa16_sto_dlpn_backward(nt,tx(:,first:last),normal(:,first:last),ialpha, &
                                  local_moments(:,:,:,1:3),local_moments(:,:,:,4:6))
      if (info/=0) return
      do l=1,3
        moments((l-1)*m+first:(l-1)*m+last,:,:)=local_moments(:,:,:,l)
        gradient_moments((l-1)*m+first:(l-1)*m+last,:,:)=local_moments(:,:,:,3+l)
      end do
      deallocate(ialpha,weights,local_moments)
    end do
  end subroutine qa16_sto3ddlpn_edge_translate_r64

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

    if (use_harmonics .and. nbd > 0) then
      call edge_harmonic_product(ncol,nbd,edge_basis,weights,p)
      call edge_moments(ncol,p,moments)
      return
    end if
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
      if (qa16_translate(m,tx,density,translated,merge(1,0,present(edge_values)),0,order+1,modes) /= 0) &
           call translate_batched(m,tx,density,translated,present(edge_values),.false.,modes)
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
    if (qa16_harmonic_pack(count,fields,nterms,packed,dz,up,down,real_index,imag_index,coefficients) /= 0) then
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
    end if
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
    integer :: found

    found=qa16_extreme(m,int(ncoeff,int64),at,nbd*edge_width,edge_basis,lower,upper)
    direct=found > 0
    if (found >= 0) return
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
