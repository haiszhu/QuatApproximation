module quaternion_lu_mod
  use, intrinsic :: iso_fortran_env, only: real64, int32
#ifdef QUATAPPROX16_APPLE_ARM64
  use qa16_arm_mod, only: qa16_arm_sme_available, qa16_arm_quaternion_factor, qa16_arm_quaternion_solve_adjoint, &
       qa16_arm_quaternion_solve, qa16_arm_quaternion_leaf, qa16_arm_pack_pair
#define QA16_PACK_PAIR qa16_arm_pack_pair
#elif defined(QUATAPPROX16_LINUX_X86)
  use qa16_x86_mod, only: qa16_x86_quaternion_factor, qa16_x86_adjoint_update, &
       qa16_x86_quaternion_solve, qa16_x86_quaternion_leaf, qa16_x86_pack_pair
#define QA16_PACK_PAIR qa16_x86_pack_pair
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
#elif defined(QUATAPPROX16_LINUX_X86)
    ! A 16-column panel leaves full 8-row tiles for the order-136 factors.
    if (.not. present(block_size) .and. n==136) step=16
    info=qa16_x86_quaternion_factor(n,lu,pivots,step)
    if (info >= 0) return
    info=0
    if (.not. present(block_size)) step=default_block_size
#endif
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

#ifdef QUATAPPROX16_APPLE_ARM64
    call qa16_arm_quaternion_solve_adjoint(n,lu,pivots,rhs)
    return
#endif
    ! P*A=L*U implies A^H=U^H*L^H*P. Solve the two adjoint triangular systems.
    do i=1,n
      value=rhs(i,:)
#ifdef QUATAPPROX16_LINUX_X86
      call qa16_x86_adjoint_update(n,0_int32,i-1,lu(1,i,1),rhs,value)
#else
      do j=1,i-1
        value=value-multiply(conjugate(lu(j,i,:)),rhs(j,:))
      end do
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
      call qa16_x86_adjoint_update(n,i,n-i,lu(1,i,1),rhs,value)
#else
      do j=i+1,n
        value=value-multiply(conjugate(lu(j,i,:)),rhs(j,:))
      end do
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
  ! MD'\Oadd for the rows of all targets at once. The portable solver uses
  ! sixteen real products per block update. Apple NEON recursively splits the
  ! triangular systems and uses eight products for the larger updates.
  subroutine quaternion_solve(n,nrhs,lu,pivots,rhs)
    integer, intent(in) :: n, nrhs, pivots(n)
    real(real64), intent(in) :: lu(n,n,4)
    real(real64), intent(inout) :: rhs(nrhs,n,4)
    real(real64), allocatable :: value(:,:)
#ifdef QUATAPPROX16_APPLE_ARM64
    integer, parameter :: leaf_size=8, vr16_leaf_size=20, eight_product_width=16
#elif defined(QUATAPPROX16_LINUX_X86)
    integer, parameter :: leaf_size=20, eight_product_width=16
    real(real64), allocatable :: inverse(:,:)
    real(real64) :: scaled_pivot(4)
    integer :: pivot_exponent
#endif
#if defined(QUATAPPROX16_APPLE_ARM64) || defined(QUATAPPROX16_LINUX_X86)
    integer :: i, c, ld
    real(real64), allocatable :: lu_blocks(:,:,:), rhs_blocks(:,:,:), half_products(:,:,:)
#else
    real(real64) :: q(4), scaled_pivot(4)
    integer :: i, j, c, pivot_exponent, first, last, width, left, right
#endif

#ifdef QUATAPPROX16_APPLE_ARM64
    if (qa16_arm_sme_available() /= 0) then
      call qa16_arm_quaternion_solve(n,nrhs,lu,pivots,rhs)
      return
    end if
    if (n<=0 .or. nrhs<=0) return
#elif defined(QUATAPPROX16_LINUX_X86)
    if (n<=0 .or. nrhs<=0) return
    allocate(inverse(n,4))
    do i=1,n
      pivot_exponent=exponent(maxval(abs(lu(i,i,:))))
      scaled_pivot=scale(lu(i,i,:),-pivot_exponent)
      inverse(i,:)=scale(conjugate(scaled_pivot)/sum(scaled_pivot*scaled_pivot),-pivot_exponent)
    end do
    ! For narrow fits the AVX2 leaf costs less than packing the block products.
    if (nrhs<24) then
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
#if defined(QUATAPPROX16_APPLE_ARM64) || defined(QUATAPPROX16_LINUX_X86)
    ! Rounding the split to four rows leaves either half at most n/2+2 rows.
    ! Both triangular passes and all recursion levels share the same buffers.
    ld=n/2+2
    ! For small systems pass an allocated, zero-width workspace.
    if (ld<eight_product_width) ld=0
    ! P1 and P2 reuse the first slot while their paired results wait in slots 2 and 3.
    allocate(lu_blocks(ld,ld,3),rhs_blocks(nrhs,ld,3),half_products(nrhs,ld,4))
    call solve_triangle(nrhs,value,n,rhs,1,n,.true.)
    call solve_triangle(nrhs,value,n,rhs,1,n,.false.)
#else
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
#endif

#if defined(QUATAPPROX16_APPLE_ARM64) || defined(QUATAPPROX16_LINUX_X86)
  contains

    ! Explicit shapes let the compiler vectorize across right-hand sides.
    recursive subroutine solve_triangle(nrhs,value,n,rhs,lo,hi,lower)
      integer, intent(in) :: nrhs, n, lo, hi
      real(real64), intent(inout) :: value(nrhs,4), rhs(nrhs,n,4)
      logical, intent(in) :: lower
#ifdef QUATAPPROX16_LINUX_X86
      integer :: mid
#else
      integer :: mid, first, last, stride, row, j, pivot_exponent
      real(real64) :: q(4), scaled_pivot(4)

      ! The 136-mode VR16 solve splits into 16- and 20-row diagonal blocks.
      ! Fuse each block with its internal updates across eight RHS at a time.
      if (n==136 .and. nrhs==136 .and. hi-lo+1<=vr16_leaf_size) then
        if (lower) then
          call qa16_arm_quaternion_leaf(lo-1,hi,lu,rhs)
        else
          block
            real(real64) :: inverse(4,vr16_leaf_size)
            do row=lo,hi
              pivot_exponent=exponent(maxval(abs(lu(row,row,:))))
              scaled_pivot=scale(lu(row,row,:),-pivot_exponent)
              inverse(:,row-lo+1)=scale(conjugate(scaled_pivot)/sum(scaled_pivot*scaled_pivot),-pivot_exponent)
            end do
            call qa16_arm_quaternion_leaf(lo-1,hi,lu,rhs,inverse)
          end block
        end if
        return
      end if
#endif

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

#ifdef QUATAPPROX16_LINUX_X86
      if (lower) then
        call qa16_x86_quaternion_leaf(n,nrhs,lo-1,hi,lu,rhs)
      else
        call qa16_x86_quaternion_leaf(n,nrhs,lo-1,hi,lu,rhs,inverse)
      end if
#else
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
#endif
    end subroutine solve_triangle

    ! Subtract LU(dst,src) * RHS(src) in quaternion order. The RHS index
    ! runs fastest in storage, so DGEMM computes each transposed product.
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
      call QA16_PACK_PAIR(rows,width,n,ld,lu(dst,src,4),lu(dst,src,3),lu_blocks(:,:,3),lu_blocks(:,:,1))
      call QA16_PACK_PAIR(nrhs,width,nrhs,nrhs,rhs(1,src,3),rhs(1,src,4),rhs_blocks(:,:,2),rhs_blocks(:,:,1))
      associate(lu_pack=>lu_blocks(:,:,1),rhs_pack=>rhs_blocks(:,:,1))
        call dgemm('N','T',nrhs,rows,width,-1.0_real64,rhs_pack,nrhs,lu_pack,ld,1.0_real64,rhs(1,dst,1),nrhs)
      end associate
      call QA16_PACK_PAIR(rows,width,n,ld,lu(dst,src,1),lu(dst,src,2),lu_blocks(:,:,1),lu_blocks(:,:,2))
      call QA16_PACK_PAIR(nrhs,width,nrhs,nrhs,rhs(1,src,1),rhs(1,src,2),rhs_blocks(:,:,1),rhs_blocks(:,:,3))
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
      call QA16_PACK_PAIR(rows,width,n,ld,lu(dst,src,2),lu(dst,src,4),lu_blocks(:,:,1),lu_blocks(:,:,2))
      call QA16_PACK_PAIR(nrhs,width,nrhs,nrhs,rhs(1,src,2),rhs(1,src,3),rhs_blocks(:,:,1),rhs_blocks(:,:,2))
      associate(lu_pack=>lu_blocks(:,:,1),rhs_pack=>rhs_blocks(:,:,1))
        call dgemm('N','T',nrhs,rows,width,0.5_real64,rhs_pack,nrhs,lu_pack,ld,0.0_real64,half_products(1,1,1),nrhs)
      end associate
      associate(lu_pack=>lu_blocks(:,:,2),rhs_pack=>rhs_blocks(:,:,2))
        call dgemm('N','T',nrhs,rows,width,0.5_real64,rhs_pack,nrhs,lu_pack,ld,0.0_real64,half_products(1,1,2),nrhs)
      end associate
      call QA16_PACK_PAIR(rows,width,n,ld,lu(dst,src,1),lu(dst,src,3),lu_blocks(:,:,1),lu_blocks(:,:,2))
      call QA16_PACK_PAIR(nrhs,width,nrhs,nrhs,rhs(1,src,1),rhs(1,src,4),rhs_blocks(:,:,2),rhs_blocks(:,:,1))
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
#endif
  end subroutine quaternion_solve

end module
