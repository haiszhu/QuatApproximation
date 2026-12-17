module quaternion_lu_mod
  use, intrinsic :: iso_fortran_env, only: real64, int32
#ifdef QUATAPPROX16_APPLE_ARM64
  use qa16_arm_mod, only: qa16_arm_sme_available, qa16_arm_quaternion_factor, qa16_arm_quaternion_solve_adjoint, &
       qa16_arm_quaternion_solve
#endif
#ifdef QUATAPPROX16_LINUX_X86
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use qa16_x86_mod, only: qa16_x86_panel, qa16_x86_available, &
       qa16_x86_adjoint_update, qa16_x86_schur_update, qa16_x86_quaternion_solve
#endif
  implicit none
  private
  public :: quaternion_factor, quaternion_solve_adjoint, quaternion_solve
  ! Panel width of quaternion_factor and unknowns per block of quaternion_solve.
  integer, parameter :: default_block_size=12
  ! Each column lists the right component and sign in C -= A*B for one output component.
  integer, parameter :: right_component(4,4)=reshape([1,2,3,4, 2,1,4,3, 3,4,1,2, 4,3,2,1],[4,4])
  real(real64), parameter :: update_sign(4,4)=reshape([ &
       -1.0_real64, 1.0_real64, 1.0_real64, 1.0_real64, &
       -1.0_real64,-1.0_real64,-1.0_real64, 1.0_real64, &
       -1.0_real64, 1.0_real64,-1.0_real64,-1.0_real64, &
       -1.0_real64,-1.0_real64, 1.0_real64,-1.0_real64],[4,4])
#ifdef QUATAPPROX16_APPLE_ARM64
  ! Wider panels amortize the SME tile loads of the trailing update.
  integer, parameter :: arm_block_size=16
#endif

  interface
    subroutine dgemm(transa,transb,m,n,k,alpha,a,lda,b,ldb,beta,c,ldc)
      import :: real64, int32
      character(len=1), intent(in) :: transa, transb
      integer(int32), intent(in) :: m, n, k, lda, ldb, ldc
      real(real64), intent(in) :: alpha, beta, a(lda,*), b(ldb,*)
      real(real64), intent(inout) :: c(ldc,*)
    end subroutine
  end interface

contains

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

  subroutine quaternion_factor(n,lu,pivots,info,block_size)
    integer, intent(in) :: n
    real(real64), intent(inout) :: lu(n,n,4)
    integer, intent(out) :: pivots(n), info
    integer, intent(in), optional :: block_size
    real(real64) :: scores(n), scale, inv_pivot(4), scaled_pivot(4), pivot_scale, upper(4), swap
    integer :: k, pivot, i, j, component, first, last, width, trailing, step, left, right, h

#ifdef QUATAPPROX16_LINUX_X86
    logical :: use_x86

    use_x86=qa16_x86_available() /= 0
    if (use_x86) use_x86=all(ieee_is_finite(lu))
#endif
    info=0
    step=default_block_size
    if (present(block_size)) step=max(1,block_size)
#ifdef QUATAPPROX16_APPLE_ARM64
    ! The same factorization with the panel on NEON and the trailing update
    ! on SME or, without it, through dgemm. It declines a matrix with a
    ! nonfinite entry, which keeps the reference path below.
    if (.not. present(block_size) .and. qa16_arm_sme_available() /= 0) step=arm_block_size
    info=qa16_arm_quaternion_factor(n,lu,pivots,step)
    if (info >= 0) return
    info=0
    step=default_block_size
    if (present(block_size)) step=max(1,block_size)
#endif
    do first=1,n,step
      last=min(first+step-1,n)
      width=last-first+1
#ifdef QUATAPPROX16_LINUX_X86
      if (use_x86) then
        info=qa16_x86_panel(n,first-1,last,lu,pivots,scores)
        if (info/=0) return
        if (last<n) call qa16_x86_schur_update(n,first-1,last,lu)
        cycle
      end if
#endif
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
#ifdef QUATAPPROX16_LINUX_X86
    logical :: use_x86
#endif

#ifdef QUATAPPROX16_APPLE_ARM64
    call qa16_arm_quaternion_solve_adjoint(n,lu,pivots,rhs)
    return
#endif
#ifdef QUATAPPROX16_LINUX_X86
    use_x86=qa16_x86_available() /= 0
#endif
    ! P*A=L*U implies A^H=U^H*L^H*P. Solve the two adjoint triangular systems.
    do i=1,n
      value=rhs(i,:)
#ifdef QUATAPPROX16_LINUX_X86
      if (use_x86) then
        call qa16_x86_adjoint_update(n,0_int32,i-1,lu(1,i,1),rhs,value)
      else
#endif
      do j=1,i-1
        value=value-multiply(conjugate(lu(j,i,:)),rhs(j,:))
      end do
#ifdef QUATAPPROX16_LINUX_X86
      end if
#endif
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
#ifdef QUATAPPROX16_LINUX_X86
      if (use_x86) then
        call qa16_x86_adjoint_update(n,i,n-i,lu(1,i,1),rhs,value)
      else
#endif
      do j=i+1,n
        value=value-multiply(conjugate(lu(j,i,:)),rhs(j,:))
      end do
#ifdef QUATAPPROX16_LINUX_X86
      end if
#endif
      rhs(i,:)=value
    end do
    do i=n,1,-1
      swap=rhs(i,:)
      rhs(i,:)=rhs(pivots(i),:)
      rhs(pivots(i),:)=swap
    end do
  end subroutine

  ! P*A=L*U: solve A*x=rhs for nrhs right-hand sides rhs(r,:,:), quaternion
  ! components along the last dimension. With A=Q^H as qa16_lap3ddlp_fit_r64
  ! factors it, this is the transpose of the fit's real system md*x=f, RRQ's
  ! MD'\Oadd for the rows of all targets at once. A block of unknowns is
  ! solved with the products written out (multiply), the innermost loops over
  ! the right-hand sides; sixteen real dgemm products then take the block out
  ! of the remaining unknowns, as in quaternion_factor's trailing update.
  subroutine quaternion_solve(n,nrhs,lu,pivots,rhs)
    integer, intent(in) :: n, nrhs, pivots(n)
    real(real64), intent(in) :: lu(n,n,4)
    real(real64), intent(inout) :: rhs(nrhs,n,4)
    real(real64), allocatable :: value(:,:)
    real(real64) :: q(4), scaled_pivot(4)
    integer :: i, j, c, pivot_exponent, first, last, width, left, right
#ifdef QUATAPPROX16_LINUX_X86
    real(real64), allocatable :: inverse(:,:)
#endif

#ifdef QUATAPPROX16_APPLE_ARM64
    if (qa16_arm_sme_available() /= 0) then
      call qa16_arm_quaternion_solve(n,nrhs,lu,pivots,rhs)
      return
    end if
#endif
#ifdef QUATAPPROX16_LINUX_X86
    if (nrhs >= 4 .and. qa16_x86_available() /= 0) then
      allocate(inverse(n,4))
      do i=1,n
        pivot_exponent=exponent(maxval(abs(lu(i,i,:))))
        scaled_pivot=scale(lu(i,i,:),-pivot_exponent)
        inverse(i,:)=scale(conjugate(scaled_pivot)/sum(scaled_pivot*scaled_pivot),-pivot_exponent)
      end do
      call qa16_x86_quaternion_solve(n,nrhs,lu,pivots,inverse,rhs)
      return
    end if
#endif
    allocate(value(nrhs,4))
    do i=1,n
      if (pivots(i) == i) cycle
      do c=1,4
        value(:,1)=rhs(:,i,c)
        rhs(:,i,c)=rhs(:,pivots(i),c)
        rhs(:,pivots(i),c)=value(:,1)
      end do
    end do
    ! Unit lower triangle, top to bottom.
    do first=1,n,default_block_size
      last=min(first+default_block_size-1,n)
      width=last-first+1
      do i=first+1,last
        value=rhs(:,i,:)
        do j=first,i-1
          q=lu(i,j,:)
          value(:,1)=value(:,1)-q(1)*rhs(:,j,1)+q(2)*rhs(:,j,2)+q(3)*rhs(:,j,3)+q(4)*rhs(:,j,4)
          value(:,2)=value(:,2)-q(1)*rhs(:,j,2)-q(2)*rhs(:,j,1)-q(3)*rhs(:,j,4)+q(4)*rhs(:,j,3)
          value(:,3)=value(:,3)-q(1)*rhs(:,j,3)+q(2)*rhs(:,j,4)-q(3)*rhs(:,j,1)-q(4)*rhs(:,j,2)
          value(:,4)=value(:,4)-q(1)*rhs(:,j,4)-q(2)*rhs(:,j,3)+q(3)*rhs(:,j,2)-q(4)*rhs(:,j,1)
        end do
        rhs(:,i,:)=value
      end do
      if (last == n) exit
      do c=1,4
        do left=1,4
          right=right_component(left,c)
          call dgemm('N','T',nrhs,n-last,width,update_sign(left,c),rhs(1,first,right),nrhs, &
               lu(last+1,first,left),n,1.0_real64,rhs(1,last+1,c),nrhs)
        end do
      end do
    end do
    ! Upper triangle, bottom to top, with the pivot inverses.
    do last=n,1,-default_block_size
      first=max(last-default_block_size+1,1)
      width=last-first+1
      do i=last,first,-1
        value=rhs(:,i,:)
        do j=i+1,last
          q=lu(i,j,:)
          value(:,1)=value(:,1)-q(1)*rhs(:,j,1)+q(2)*rhs(:,j,2)+q(3)*rhs(:,j,3)+q(4)*rhs(:,j,4)
          value(:,2)=value(:,2)-q(1)*rhs(:,j,2)-q(2)*rhs(:,j,1)-q(3)*rhs(:,j,4)+q(4)*rhs(:,j,3)
          value(:,3)=value(:,3)-q(1)*rhs(:,j,3)+q(2)*rhs(:,j,4)-q(3)*rhs(:,j,1)-q(4)*rhs(:,j,2)
          value(:,4)=value(:,4)-q(1)*rhs(:,j,4)-q(2)*rhs(:,j,3)+q(3)*rhs(:,j,2)-q(4)*rhs(:,j,1)
        end do
        ! Left division by the pivot, whose inverse is formed scaled by a power
        ! of two as in quaternion_solve_adjoint.
        pivot_exponent=exponent(maxval(abs(lu(i,i,:))))
        scaled_pivot=scale(lu(i,i,:),-pivot_exponent)
        q=scale(conjugate(scaled_pivot)/sum(scaled_pivot*scaled_pivot),-pivot_exponent)
        rhs(:,i,1)=q(1)*value(:,1)-q(2)*value(:,2)-q(3)*value(:,3)-q(4)*value(:,4)
        rhs(:,i,2)=q(1)*value(:,2)+q(2)*value(:,1)+q(3)*value(:,4)-q(4)*value(:,3)
        rhs(:,i,3)=q(1)*value(:,3)-q(2)*value(:,4)+q(3)*value(:,1)+q(4)*value(:,2)
        rhs(:,i,4)=q(1)*value(:,4)+q(2)*value(:,3)-q(3)*value(:,2)+q(4)*value(:,1)
      end do
      if (first == 1) exit
      do c=1,4
        do left=1,4
          right=right_component(left,c)
          call dgemm('N','T',nrhs,first-1,width,update_sign(left,c),rhs(1,first,right),nrhs, &
               lu(1,first,left),n,1.0_real64,rhs(1,1,c),nrhs)
        end do
      end do
    end do
  end subroutine

end module
