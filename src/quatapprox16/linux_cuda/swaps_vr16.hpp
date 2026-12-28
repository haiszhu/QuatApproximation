#pragma once
#include <cuda_runtime_api.h>

namespace qa16 {
// Blocking setup uses the default stream. Write the last bad index + 1 and
// the number of level-3 fallbacks into a zero-initialized two-int summary.
// During SSQ setup, slots also assigns compact indices to level-4 edges
// and returns their count in the second word.
cudaError_t summarize(int count, const int *info, const int *levels, int *summary, int *slots=nullptr);

// Project the cubic remainder of the nonreal level-4 edges into
// cubic(3,order,slots) and set their w3 to one. A Stokes plan also supplies
// root(16,slots) for its extra edge term. Other plans pass null. With dn, for
// the DLP traction, moments holds K3 and K5 and root has 32 rows.
template<class T>
cudaError_t prepare_swaps(int patches,int order,const int *offsets,int *slot,const T *roots,
    const T *gl,const T *wgl,const T *moments,const T *edge,const T *ds,
    const T *tx,const T *frame,const T *w1,T *w3,T *cubic,T *jac,int *status,T *root,bool dn=false);
}
