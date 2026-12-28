! What MATLAB calls: the steps of src/quatapprox.f90, with no mathematics of its own. ref is an address in MATLAB. A size
! written as 1 or * is one that ref has: only the rank counts here.
subroutine qa_build_fit_r64_mex(ikernel,ref,device,npatches,frame,nv,sx,snx,rts,rps,r_vert,nr,edge,deriv,nd,nf,f,fit, &
      info)
  use iso_fortran_env, only: r64=>real64, int64
  use iso_c_binding, only: c_f_pointer, c_null_ptr
  use quatapprox, only: qa_tables, qa_build_fit_r64
  implicit none
  integer(int64), intent(in) :: ref                          ! address
  integer, intent(in) :: ikernel,device,npatches,nv,nr,nd,nf
  real(r64), intent(in) :: frame(13,npatches),sx(3,nv,npatches),snx(3,nv,npatches),rts(3,nv,npatches), &
      rps(3,nv,npatches),r_vert(3,3,npatches),edge(3,nr,3,npatches),deriv(3,nr,3,npatches),f(nd,nv,nf,npatches)
  real(r64), intent(inout) :: fit(1,*)
  integer, intent(out) :: info
  type(qa_tables), pointer :: tables
  call c_f_pointer(transfer(ref,c_null_ptr),tables)
  call qa_build_fit_r64(ikernel,tables,device,npatches,frame,nv,sx,snx,rts,rps,r_vert,nr,edge,deriv,nd,nf,f,fit,info)
end subroutine

subroutine qa_build_fit_map_r64_mex(ikernel,ref,device,npatches,frame,nv,sx,snx,rts,rps,r_vert,nr,edge,deriv,nin,fit, &
      info)
  use iso_fortran_env, only: r64=>real64, int64
  use iso_c_binding, only: c_f_pointer, c_null_ptr
  use quatapprox, only: qa_tables, qa_build_fit_map_r64
  implicit none
  integer(int64), intent(in) :: ref                          ! address
  integer, intent(in) :: ikernel,device,npatches,nv,nr,nin
  real(r64), intent(in) :: frame(13,npatches),sx(3,nv,npatches),snx(3,nv,npatches),rts(3,nv,npatches), &
      rps(3,nv,npatches),r_vert(3,3,npatches),edge(3,nr,3,npatches),deriv(3,nr,3,npatches)
  real(r64), intent(inout) :: fit(1,*)
  integer, intent(out) :: info
  type(qa_tables), pointer :: tables
  call c_f_pointer(transfer(ref,c_null_ptr),tables)
  call qa_build_fit_map_r64(ikernel,tables,device,npatches,frame,nv,sx,snx,rts,rps,r_vert,nr,edge,deriv,nin,fit,info)
end subroutine

subroutine qa_translate_edge_integrand_r64_mex(ikernel,ref,device,npatches,local_start,m,tx,group,frame,qhat,nr,edge, &
      deriv,nd,nf,fit,rfc,troot,weff1,weff3,weff5,correction,omega,nc,uc,info,tnx)
  use iso_fortran_env, only: r64=>real64, int64
  use iso_c_binding, only: c_f_pointer, c_null_ptr
  use quatapprox, only: qa_tables, qa_translate_edge_integrand_r64
  implicit none
  integer(int64), intent(in) :: ref                          ! address
  integer, intent(in) :: ikernel,device,npatches,nr,nd,nf,nc,group(m)
  integer(int64), intent(in) :: m,local_start(npatches+1),rfc(3,m)
  complex(r64), intent(in) :: troot(3,m),correction(1,3,*)
  real(r64), intent(in) :: tx(3,m),frame(13,npatches),qhat(3,npatches),edge(3,nr,3,npatches),deriv(3,nr,3,npatches), &
      fit(1,*),weff1(1,3,*),weff3(1,3,*),weff5(1,3,*),omega(m),tnx(3,m)
  real(r64), intent(inout) :: uc(nc,nf,m)
  integer, intent(out) :: info
  type(qa_tables), pointer :: tables
  call c_f_pointer(transfer(ref,c_null_ptr),tables)
  call qa_translate_edge_integrand_r64(ikernel,tables,device,npatches,local_start,m,tx,group,frame,qhat,nr,edge,deriv, &
      nd,nf,fit,rfc,troot,weff1,weff3,weff5,correction,omega,nc,uc,info,tnx)
end subroutine

subroutine qa_edge_translate_r64_mex(ikernel,ref,device,npatches,local_start,m,tx,group,frame,qhat,nr,edge,deriv,nin, &
      fit,rfc,troot,weff1,weff3,weff5,correction,omega,nc,near,info,tnx)
  use iso_fortran_env, only: r64=>real64, int64
  use iso_c_binding, only: c_f_pointer, c_null_ptr
  use quatapprox, only: qa_tables, qa_edge_translate_r64
  implicit none
  integer(int64), intent(in) :: ref                          ! address
  integer, intent(in) :: ikernel,device,npatches,nr,nin,nc,group(m)
  integer(int64), intent(in) :: m,local_start(npatches+1),rfc(3,m)
  complex(r64), intent(in) :: troot(3,m),correction(1,3,*)
  real(r64), intent(in) :: tx(3,m),frame(13,npatches),qhat(3,npatches),edge(3,nr,3,npatches),deriv(3,nr,3,npatches), &
      fit(1,*),weff1(1,3,*),weff3(1,3,*),weff5(1,3,*),omega(m),tnx(3,m)
  real(r64), intent(inout) :: near(1,*)
  integer, intent(out) :: info
  type(qa_tables), pointer :: tables
  call c_f_pointer(transfer(ref,c_null_ptr),tables)
  call qa_edge_translate_r64(ikernel,tables,device,npatches,local_start,m,tx,group,frame,qhat,nr,edge,deriv,nin,fit, &
      rfc,troot,weff1,weff3,weff5,correction,omega,nc,near,info,tnx)
end subroutine
