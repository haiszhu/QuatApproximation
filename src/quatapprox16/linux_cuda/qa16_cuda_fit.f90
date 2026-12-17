! Host bindings to the device LU, scalar DLP fits and FP64 vector fits.
module qa16_cuda_fit_mod
  use iso_c_binding, only: c_int, c_ptr
  implicit none
  private
  public :: qa16_cuda_quaternion_factor, qa16_cuda_lap3ddlp_fit_r64
  public :: qa16_cuda_vector_fit_r64, qa16_cuda_vector_fit_many_r64

  public :: qa16_cuda_quaternion_factor_f32_rows, qa16_cuda_lap3ddlp_fit_r32

  interface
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
