import numpy as np
import cupy as cp

def init_linmats(kx,ky,pars,n_hyper=1):
    # Initializing the linear matrices
    kapn,kapt,kapb,Gamma,D,H = [
        pars[l] for l in ['kapn','kapt','kapb','Gamma','D','H']
    ]
    kx = cp.asarray(kx)
    ky = cp.asarray(ky)
    kpsq = kx**2 + ky**2

    sigk = ky>0
    Lk=sigk+kpsq
    lm=cp.zeros(kx.shape+(2,2),dtype=cp.complex64)
    lm[:,0,0]=-Gamma*kapb*ky-1j*D*kpsq**n_hyper-1j*sigk*H/kpsq**2
    lm[:,0,1]=(kapn+kapt)*ky-Gamma*(kapn+kapt)*ky*kpsq
    lm[:,1,0]=-kapb*ky/Lk
    lm[:,1,1]=(kapn*ky-(kapn+kapt)*ky*kpsq)/Lk-1j*D*kpsq**n_hyper-1j*sigk*H/kpsq**2

    return lm

def linfreq(kx, ky, pars, n_hyper=1):
    lm = init_linmats(kx, ky, pars, n_hyper=n_hyper)
    w = cp.linalg.eigvals(lm)
    iw = cp.argsort(-w.imag, axis=-1)
    lam = cp.take_along_axis(w, iw, axis=-1)
    return cp.asnumpy(lam)

def gam_max(kx, ky, kapn, kapt, kapb, Gamma, D, H, n_hyper=1):
    base_pars={'kapn':kapn,
        'kapt':kapt,
        'kapb':kapb,
        'Gamma':Gamma,
        'D':D,
        'H':H}

    om=linfreq(kx,ky,base_pars, n_hyper=n_hyper)
    gam=om.imag[:,0]
    return np.max(gam)

def ky_max(kx, ky, kapn, kapt, kapb, Gamma, D, H, n_hyper=1):
    if isinstance(ky, cp.ndarray):
        kx = kx.get()
        ky = ky.get()

    base_pars={'kapn':kapn,
        'kapt':kapt,
        'kapb':kapb,
        'Gamma':Gamma,
        'D':D,
        'H':H}

    om=linfreq(kx, ky, base_pars, n_hyper=n_hyper)
    gam=om.imag[:,0]
    return ky[np.argmax(gam)]

def Dturb(kx, ky, kapn, kapt, kapb, Gamma, D, H, n_hyper=1):
    if isinstance(ky, cp.ndarray):
        kx = kx.get()
        ky = ky.get()

    base_pars={'kapn':kapn,
        'kapt':kapt,
        'kapb':kapb,
        'Gamma':Gamma,
        'D':D,
        'H':H}

    om=linfreq(kx, ky, base_pars, n_hyper=n_hyper)
    gam=om.imag[:,0]
    return gam/(kx**2+ky**2)
