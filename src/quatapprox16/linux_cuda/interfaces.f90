! Fortran interfaces to launch.h.
! Host bindings to the device LU, scalar DLP fits and FP64 vector fits.
module qa16_cuda_fit_mod
  use iso_c_binding, only: c_int, c_ptr
  implicit none
  private
  public :: qa16_cuda_quaternion_factor, qa16_cuda_lap3ddlp_fit_r64
  public :: qa16_cuda_vector_fit_r64, qa16_cuda_vector_fit_many_r64, qa16_cuda_polynomial_fit_r64

  public :: qa16_cuda_quaternion_factor_f32_rows, qa16_cuda_lap3ddlp_fit_r32

  integer(c_int), parameter, public :: QA16_FIT_SCALAR=0, QA16_FIT_VECTOR=1, QA16_FIT_NORMAL=2, QA16_FIT_SLP=3
  integer, parameter, public :: QA16_QR8_MODES=36, QA16_QR8_FLOATS=4*(136*36+36*37/2)
  public :: qa16_cuda_factor_qr8_r32, qa16_cuda_fit_qr8_r32

  interface
    integer(c_int) function qa16_cuda_factor_qr8_r32(count,grad,qr,info,stream) bind(C)
      import c_int, c_ptr
      integer(c_int), value :: count
      type(c_ptr), value :: grad,qr,info,stream
    end function
    integer(c_int) function qa16_cuda_fit_qr8_r32(count,kind,qr,info,sigma,normal,frame,fm,a,stream) bind(C)
      import c_int, c_ptr
      integer(c_int), value :: count,kind
      type(c_ptr), value :: qr,info,sigma,normal,frame,fm,a,stream
    end function
    integer(c_int) function qa16_cuda_quaternion_factor(count,lu,pivots,info,stream) bind(C)
      import c_int, c_ptr
      integer(c_int), value :: count
      type(c_ptr), value :: lu,pivots,info,stream
    end function
    integer(c_int) function qa16_cuda_lap3ddlp_fit_r64(count,grad,sigma,lu,pivots,info,a,stream) bind(C)
      import c_int, c_ptr
      integer(c_int), value :: count
      type(c_ptr), value :: grad,sigma,lu,pivots,info,a,stream
    end function
    integer(c_int) function qa16_cuda_vector_fit_r64(count,grad,vector,lu,pivots,info,a,stream) bind(C)
      import c_int, c_ptr
      integer(c_int), value :: count
      type(c_ptr), value :: grad,vector,lu,pivots,info,a,stream
    end function
    integer(c_int) function qa16_cuda_vector_fit_many_r64(count,nrhs,grad,vector,lu,pivots,info,a,stream) bind(C)
      import c_int, c_ptr
      integer(c_int), value :: count,nrhs
      type(c_ptr), value :: grad,vector,lu,pivots,info,a,stream
    end function
    integer(c_int) function qa16_cuda_polynomial_fit_r64(count,kind,values,lu,pivots,info,normal,frame,fm,a,stream) bind(C)
      import c_int, c_ptr
      integer(c_int), value :: count,kind
      type(c_ptr), value :: values,lu,pivots,info,normal,frame,fm,a,stream
    end function
    integer(c_int) function qa16_cuda_quaternion_factor_f32_rows(count,lu,pivots,info,stream) bind(C)
      import c_int, c_ptr
      integer(c_int), value :: count
      type(c_ptr), value :: lu,pivots,info,stream
    end function
    integer(c_int) function qa16_cuda_lap3ddlp_fit_r32(count,grad,sigma,lu,pivots,info,a,stream) bind(C)
      import c_int, c_ptr
      integer(c_int), value :: count
      type(c_ptr), value :: grad,sigma,lu,pivots,info,a,stream
    end function
  end interface
end module

! Host bindings to the opt-in CUDA DLP and DLPn edge routines.
module qa16_cuda_edge_mod
  use iso_c_binding, only: c_int, c_double, c_float, c_ptr
  implicit none
  private
  public :: qa16_cuda_edge_create, qa16_cuda_edge_destroy
  public :: qa16_cuda_edge_pack_r64, qa16_cuda_edge_pack_r32
  public :: qa16_cuda_lap3ddlp_edge_r64, qa16_cuda_lap3ddlp_edge_r32

  public :: qa16_cuda_fused_create, qa16_cuda_fused_create_device, qa16_cuda_fused_destroy
  public :: qa16_cuda_lap3ddlp_fused_r64, qa16_cuda_lap3ddlp_fused_r32, qa16_cuda_lap3ddlp_fused_mixed

  public :: qa16_cuda_lap3ddlpn_fused_r64, qa16_cuda_lap3ddlpn_fused_r32

  interface
    integer(c_int) function qa16_cuda_edge_create(plan, patches, order, counts) bind(C)
      import c_int, c_ptr
      type(c_ptr), intent(out) :: plan
      integer(c_int), value :: patches, order
      integer(c_int), intent(in) :: counts(*)
    end function

    integer(c_int) function qa16_cuda_edge_destroy(plan) bind(C)
      import c_int, c_ptr
      type(c_ptr), value :: plan
    end function

    ! Convert one patch on the host. The last column is zero padding.
    integer(c_int) function qa16_cuda_edge_pack_r64(order, edge_basis, harmonics) bind(C)
      import c_int, c_double
      integer(c_int), value :: order
      real(c_double), intent(in) :: edge_basis(3*order,900)
      real(c_double), intent(out) :: harmonics(3*order,256)
    end function

    integer(c_int) function qa16_cuda_edge_pack_r32(order, edge_basis, harmonics) bind(C)
      import c_int, c_double, c_float
      integer(c_int), value :: order
      real(c_double), intent(in) :: edge_basis(3*order,900)
      real(c_float), intent(out) :: harmonics(3*order,256)
    end function

    ! All arrays here are device addresses. A null stream selects the default.
    integer(c_int) function qa16_cuda_lap3ddlp_edge_r64(plan, tx, sxbd, dsxbd, harmonics, at, g1, g3, gas, stream) bind(C)
      import c_int, c_ptr
      type(c_ptr), value :: plan, tx, sxbd, dsxbd, harmonics, at, g1, g3, gas, stream
    end function

    integer(c_int) function qa16_cuda_lap3ddlp_edge_r32(plan, tx, sxbd, dsxbd, harmonics, at, g1, g3, gas, stream) bind(C)
      import c_int, c_ptr
      type(c_ptr), value :: plan, tx, sxbd, dsxbd, harmonics, at, g1, g3, gas, stream
    end function

    integer(c_int) function qa16_cuda_fused_create(plan, patches, order, counts) bind(C)
      import c_int, c_ptr
      type(c_ptr), intent(out) :: plan
      integer(c_int), value :: patches, order
      integer(c_int), intent(in) :: counts(*)
    end function

    ! Borrow device offsets(0:patches) from the routing plan.
    integer(c_int) function qa16_cuda_fused_create_device(plan, patches, order, pairs, offsets) bind(C)
      import c_int, c_ptr
      type(c_ptr), intent(out) :: plan
      integer(c_int), value :: patches, order, pairs
      type(c_ptr), value :: offsets
    end function

    integer(c_int) function qa16_cuda_fused_destroy(plan) bind(C)
      import c_int, c_ptr
      type(c_ptr), value :: plan
    end function

    ! All arrays here are device addresses. A null stream selects the default.
    integer(c_int) function qa16_cuda_lap3ddlp_fused_mixed(plan, tx, sxbd, dsxbd, harmonics, a, g1, g3, gas, stream) bind(C)
      import c_int, c_ptr
      type(c_ptr), value :: plan, tx, sxbd, dsxbd, harmonics, a, g1, g3, gas, stream
    end function

    integer(c_int) function qa16_cuda_lap3ddlp_fused_r64(plan, tx, sxbd, dsxbd, harmonics, a, g1, g3, gas, stream) bind(C)
      import c_int, c_ptr
      type(c_ptr), value :: plan, tx, sxbd, dsxbd, harmonics, a, g1, g3, gas, stream
    end function
    integer(c_int) function qa16_cuda_lap3ddlp_fused_r32(plan, tx, sxbd, dsxbd, harmonics, a, g1, g3, gas, stream) bind(C)
      import c_int, c_ptr
      type(c_ptr), value :: plan, tx, sxbd, dsxbd, harmonics, a, g1, g3, gas, stream
    end function
    ! Device output shapes are (3,3*order,pairs) for the field and the
    ! three derivative contractions and (4,0:3,pairs) for the linear terms.
    integer(c_int) function qa16_cuda_lap3ddlpn_fused_r64(plan,tx,sx,ds,h,a,field,dot,linear,stream) bind(C)
      import c_int, c_ptr
      type(c_ptr), value :: plan,tx,sx,ds,h,a,field,dot,linear,stream
    end function
    integer(c_int) function qa16_cuda_lap3ddlpn_fused_r32(plan,tx,sx,ds,h,a,field,dot,linear,stream) bind(C)
      import c_int, c_ptr
      type(c_ptr), value :: plan,tx,sx,ds,h,a,field,dot,linear,stream
    end function
  end interface
end module qa16_cuda_edge_mod

! Device pointers in Fortran array order.
module qa16_cuda_precompute_mod
  use iso_c_binding, only: c_int,c_ptr
  implicit none
  private
  public :: qa16_cuda_lap3ddlp_precompute_r64, qa16_cuda_local_targets_r64
  public :: qa16_cuda_lap3ddlp_precompute_r32, qa16_cuda_local_targets_r32
  public :: qa16_cuda_precompute_qr8_r32
  interface
    integer(c_int) function qa16_cuda_lap3ddlp_precompute_r64(count,order,sx,sw,vertices,edge,deriv, &
        frame,grad,lu,fm,local_edge,local_deriv,harmonics,info,stream) bind(C)
      import c_int,c_ptr
      integer(c_int), value :: count,order
      type(c_ptr), value :: sx,sw,vertices,edge,deriv,frame,grad,lu,fm,local_edge,local_deriv,harmonics,info,stream
    end function
    integer(c_int) function qa16_cuda_local_targets_r64(count,offsets,frame,tx,local_tx,stream) bind(C)
      import c_int,c_ptr
      integer(c_int), value :: count
      type(c_ptr), value :: offsets,frame,tx,local_tx,stream
    end function
    integer(c_int) function qa16_cuda_lap3ddlp_precompute_r32(count,order,sx,sw,vertices,edge,deriv, &
        frame,grad,lu,fm,local_edge,local_deriv,harmonics,info,stream) bind(C)
      import c_int,c_ptr
      integer(c_int), value :: count,order
      type(c_ptr), value :: sx,sw,vertices,edge,deriv,frame,grad,lu,fm,local_edge,local_deriv,harmonics,info,stream
    end function
    integer(c_int) function qa16_cuda_precompute_qr8_r32(count,order,sx,sw,vertices,edge,deriv, &
        frame,grad,fm,local_edge,local_deriv,harmonics,info,stream) bind(C)
      import c_int,c_ptr
      integer(c_int), value :: count,order
      type(c_ptr), value :: sx,sw,vertices,edge,deriv,frame,grad,fm,local_edge,local_deriv,harmonics,info,stream
    end function
    integer(c_int) function qa16_cuda_local_targets_r32(count,offsets,frame,tx,local_tx,stream) bind(C)
      import c_int,c_ptr
      integer(c_int), value :: count
      type(c_ptr), value :: offsets,frame,tx,local_tx,stream
    end function
  end interface
end module
