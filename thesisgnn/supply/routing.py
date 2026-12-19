"""Map a global cold-row budget to the two sampling routes.

Locality mode gives CPU-resident IDs priority, avoiding unnecessary GPU-ID
round trips. For equal expected cold demand per batch, the weighted CPU row
fraction remains exactly rho. Actual row fractions are measured, not assumed;
varying per-batch cold demand and the final partial batch can introduce drift.
"""


def cold_fraction(alpha, rho, mode, allocation):
    if allocation=='uniform': return rho
    if allocation!='locality': raise ValueError(allocation)
    if mode=='cpu': return min(1.,rho/(1.-alpha)) if alpha<1 else 0.
    return max(0.,(rho-(1.-alpha))/alpha) if alpha>0 else 0.
