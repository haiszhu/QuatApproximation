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
