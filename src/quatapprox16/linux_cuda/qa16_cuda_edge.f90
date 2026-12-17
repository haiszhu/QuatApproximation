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
