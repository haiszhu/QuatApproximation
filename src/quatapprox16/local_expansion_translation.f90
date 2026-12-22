module local_expansion_translation_mod
  use, intrinsic :: iso_fortran_env, only: real64, int32, int64
#ifdef QUATAPPROX16_APPLE_ARM64
  use qa16_arm_mod, only: qa16_arm_translate, qa16_arm_omegasdlp
#elif defined(QUATAPPROX16_LINUX_X86)
  use qa16_x86_mod, only: qa16_x86_translate, qa16_x86_omegasdlp
#endif
  implicit none
  private
  public :: qa16_lap3ddlp_translate_r64, qa16_lap3dslp_translate_r64, qa16_solid_harmonics_r64
  public :: qa16_lap3ddlpn_translate_r64, qa16_omegasdlp_r64
  public :: qa16_lap3ddlpnn_translate_r64
  public :: translate_batched  ! Used by the edge projection, not re-exported by qa16_lap3d_mod.

  integer, parameter :: nterms=16, nsource=136, ncoeff=153, nmodes=(nterms+1)**2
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

  ! df, when given, holds the gradients.
  subroutine qa16_solid_harmonics_r64(n, x, f, df)
    integer(int64), intent(in) :: n
    real(real64), intent(in) :: x(3,n)
    complex(real64), intent(out) :: f(nmodes,n)
    complex(real64), intent(out), optional :: df(3,nmodes,n)
    real(real64) :: first(0:nterms,0:nterms), second(0:nterms,0:nterms)
    complex(real64) :: harmonics(0:nterms,-nterms:nterms), gradients(3,0:nterms,-nterms:nterms)
    integer(int64) :: point
    integer :: l, lo, hi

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
#ifdef QUATAPPROX16_APPLE_ARM64
    call qa16_arm_translate(m,tx,a,at,0,0)
#elif defined(QUATAPPROX16_LINUX_X86)
    call qa16_x86_translate(m,tx,a,at,0,0)
#else
    call translate_batched(m,tx,a,at,.false.,.false.)
#endif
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
#ifdef QUATAPPROX16_LINUX_X86
    call qa16_x86_translate(m,tx,a,at,1,0)
    return
#endif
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
#ifdef QUATAPPROX16_LINUX_X86
    call qa16_x86_translate(m,tx,a,at,0,1)
    return
#endif
    call translate_batched(m,tx,a,at,.false.,.true.)
  end subroutine

  ! Value, x,y,z and xx,xy,xz,yy,yz,zz of the same scalar DLP translation.
  ! Use the scaled harmonic differentiation law of stokesdlpn16/translation.
  ! Keep all six ordinary second derivatives, including the diagonal entries.
  subroutine qa16_lap3ddlpnn_translate_r64(m,tx,a,at)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(3,m),a(4,nsource)
    complex(real64), intent(out) :: at(4,ncoeff,0:9,m)
    complex(real64), parameter :: eye=(0._real64,1._real64)
    real(real64) :: first(0:nterms,0:nterms),second(0:nterms,0:nterms)
    real(real64) :: fact(0:2*nterms),norm(0:nterms,0:nterms),coef(4,nsource),ratio
    complex(real64) :: h(0:nterms,-nterms:nterms),jet(-nterms:nterms,0:9,0:nterms-1)
    complex(real64) :: row(4,0:9),z(0:9),g(3)
    integer(int64) :: t
    integer :: n,p,l,k,d,s,col

    if (m<=0) return
    call harmonic_recurrence(first,second)
    fact(0)=1
    do n=1,2*nterms
      fact(n)=n*fact(n-1)
    end do
    do n=0,nterms
      do p=0,n
        norm(n,p)=sqrt(fact(n-p)*fact(n+p))
        if (p==0) cycle
        col=n*(n-1)/2+p
        coef(:,col)=a(:,col)*norm(n,p)
      end do
    end do
    coef(2:4,:)=-coef(2:4,:)

    do t=1,m
      call solid_harmonics(-tx([2,3,1],t),first,second,h)
      ! Only the internal scaled harmonics carry the (-1)^p phase at -p.
      ! At -tx, differentiation contributes one minus sign at each order.
      jet=0
      do d=0,nterms-1
        do p=0,d
          jet(p,0,d)=h(d,p)/norm(d,p)
          if (p>0) jet(-p,0,d)=(-1)**p*conjg(jet(p,0,d))
        end do
        if (d==0) cycle
        do p=-d,d
          jet(p,1:3,d)=-lower(jet(:,0,d-1),p)
          if (d<2) cycle
          jet(p,4:6,d)=-lower(jet(:,1,d-1),p)
          g=-lower(jet(:,2,d-1),p)
          jet(p,7:8,d)=g(2:3)
          g=-lower(jet(:,3,d-1),p)
          jet(p,9,d)=g(3)
        end do
      end do
      at(:,1,:,t)=0
      do l=1,nterms
        do k=0,l
          row=0
          do n=l,nterms
            d=n-l
            ratio=(-1)**d*fact(max(0,l-2))*fact(d)/(norm(l,k)*fact(n-1))
            do p=max(1,k-d),k+d
              col=n*(n-1)/2+p
              if (k==0) then
                z=aimag(jet(p,:,d))
              else
                z=-eye*jet(p-k,:,d)
                if (p+k<=d) z=z+(-1)**k*eye*conjg(jet(p+k,:,d))
              end if
              do s=0,9
                row(:,s)=row(:,s)+coef(:,col)*(ratio*z(s))
              end do
            end do
          end do
          at(:,(l+1)*(l+2)/2-k,:,t)=row
        end do
      end do
    end do
  contains
    pure function lower(prev,k) result(grad)
      complex(real64), intent(in) :: prev(-nterms:nterms)
      integer, intent(in) :: k
      complex(real64) :: grad(3)
      grad(1)=prev(k)
      grad(2)=(prev(k+1)-prev(k-1))/2
      grad(3)=-eye*(prev(k+1)+prev(k-1))/2
    end function lower
  end subroutine qa16_lap3ddlpnn_translate_r64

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
#ifdef QUATAPPROX16_APPLE_ARM64
    ! Split the factors by row, mode and column.
    call qa16_arm_omegasdlp(m,tx,moments,omega,merge(1,0,is_slp),merge(1,0,is_gradient))
    return
#elif defined(QUATAPPROX16_LINUX_X86)
    call qa16_x86_omegasdlp(m,tx,moments,omega,merge(1,0,is_slp),merge(1,0,is_gradient))
    return
#endif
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
