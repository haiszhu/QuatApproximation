"""The compiled steps of src/quatapprox16/quatapprox.f90, as in matlab/quatapprox.mw, on the CPU."""
from pg_launch import c16, f8, i4, i8, info, step


def qa_build_fit_r64(ikernel,ref,device,npatches,frame,nv,sx,snx,rts,rps,r_vert,nr,edge,deriv,nd,nf,f):
    """Step 4: fit the densities f of every patch, in its own frame."""
    fit = f8(None,int(ref.nfit[ikernel-1,0]),npatches)
    step('qa_build_fit_r64', f'ikernel {ikernel}, nv {nv}', device, ikernel,ref.qa,device,npatches,f8(frame,13,npatches),nv,
         f8(sx,3,nv,npatches),f8(snx,3,nv,npatches),f8(rts,3,nv,npatches),f8(rps,3,nv,npatches),f8(r_vert,3,3,npatches),nr,
         f8(edge,3,nr,3,npatches),f8(deriv,3,nr,3,npatches),nd,nf,f8(f,nd,nv,nf,npatches),fit,info)
    return fit


def qa_build_fit_map_r64(ikernel,ref,device,npatches,frame,nv,sx,snx,rts,rps,r_vert,nr,edge,deriv,nin):
    """Step 4 of the matrix: the fits of all unit densities."""
    fit = f8(None,int(ref.nmap[ikernel-1]),npatches)
    step('qa_build_fit_map_r64', f'ikernel {ikernel}, nv {nv}', device, ikernel,ref.qa,device,npatches,f8(frame,13,npatches),nv,
         f8(sx,3,nv,npatches),f8(snx,3,nv,npatches),f8(rts,3,nv,npatches),f8(rps,3,nv,npatches),f8(r_vert,3,3,npatches),nr,
         f8(edge,3,nr,3,npatches),f8(deriv,3,nr,3,npatches),nin,fit,info)
    return fit


def qa_translate_edge_integrand_r64(ikernel,ref,device,npatches,local_start,m,tx,group,frame,qhat,nr,edge,deriv,nd,nf,fit,rfc,troot,
        weff1,weff3,weff5,correction,nmoment,moments,omega,tnx,tswap,wswap):
    """Step 7: the integrals over the edges, in the frame of each patch. nclose and near_ids list the near and self targets of each
    patch, in the order of moments."""
    nc, ng, mswap = int(ref.nc[ikernel-1]), ref.ng, tswap.shape[1]
    uc, nclose, near_ids = f8(None,nc,nf,m), i8(None,npatches), i8(None,m)
    step('qa_translate_edge_integrand_r64', f'ikernel {ikernel}, nv {ref.nv}', device, ikernel,ref.qa,device,npatches,
         i8(local_start,npatches+1),i8(m),f8(tx,3,m),i4(group,m),f8(frame,13,npatches),f8(qhat,3,npatches),nr,
         f8(edge,3,nr,3,npatches),f8(deriv,3,nr,3,npatches),nd,nf,f8(fit,int(ref.nfit[ikernel-1,0]),npatches),i8(rfc,3,m),
         c16(troot,3,m),f8(weff1,ng,3,m),f8(weff3,ng,3,m),f8(weff5,ng,3,m),c16(correction,ref.ncorr,3,m),nmoment,
         f8(moments,nmoment,3,m),f8(omega,m),nc,uc,info,f8(tnx,3,m),npatches,nclose,near_ids,i8(mswap),c16(tswap,3,mswap),
         f8(wswap,8,3,mswap))
    return nc, uc, nclose, near_ids


def qa_edge_translate_r64(ikernel,ref,device,npatches,local_start,m,tx,group,frame,qhat,nr,edge,deriv,nin,fit,rfc,troot,
        weff1,weff3,weff5,correction,nmoment,moments,omega,tnx,tswap,wswap):
    """Step 7 of the matrix: the rows of those integrals."""
    nc, ng, mswap = int(ref.nc[ikernel-1]), ref.ng, tswap.shape[1]
    near, nclose, near_ids = f8(None,nc*int(ref.nd[ikernel-1])*ref.nv,m), i8(None,npatches), i8(None,m)
    step('qa_edge_translate_r64', f'ikernel {ikernel}, nv {ref.nv}', device, ikernel,ref.qa,device,npatches,
         i8(local_start,npatches+1),i8(m),f8(tx,3,m),i4(group,m),f8(frame,13,npatches),f8(qhat,3,npatches),nr,
         f8(edge,3,nr,3,npatches),f8(deriv,3,nr,3,npatches),nin,f8(fit,int(ref.nmap[ikernel-1]),npatches),i8(rfc,3,m),
         c16(troot,3,m),f8(weff1,ng,3,m),f8(weff3,ng,3,m),f8(weff5,ng,3,m),c16(correction,ref.ncorr,3,m),nmoment,
         f8(moments,nmoment,3,m),f8(omega,m),nc,near,info,f8(tnx,3,m),npatches,nclose,near_ids,i8(mswap),c16(tswap,3,mswap),
         f8(wswap,8,3,mswap))
    return nc, near, nclose, near_ids
