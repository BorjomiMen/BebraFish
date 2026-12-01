"""Phase correlation for aligning frames before forming a median."""
from functools import lru_cache

import numpy as np
from scipy import fft
from scipy.ndimage import gaussian_filter
from skimage.registration import phase_cross_correlation


@lru_cache(maxsize=8)
def registration_window(shape):
    return np.outer(np.hanning(shape[0]),np.hanning(shape[1])).astype(np.float32)

@lru_cache(maxsize=8)
def frequency_band(shape):
    fy=fft.fftfreq(shape[0])[:,None];fx=fft.fftfreq(shape[1])[None,:]
    r=np.hypot(fy,fx)
    # Explicit zeroing matters: phase normalization cancels soft attenuation.
    return (r>=1/80)&(r<=.25)

def registration_fft(image):
    image=np.asarray(image,np.float32)
    high=image-gaussian_filter(image,6.)
    high-=np.mean(high)
    value=fft.fftn(high*registration_window(image.shape))
    value*=frequency_band(image.shape)
    return value

def pair_shift(reference_fft,moving_fft,normalization='phase'):
    return phase_cross_correlation(reference_fft,moving_fft,space='fourier',
        upsample_factor=20,normalization=normalization)[0]

def peak_to_sidelobe(reference,moving):
    product=reference*np.conj(moving)
    product/=np.maximum(np.abs(product),np.finfo(np.float32).eps)
    corr=np.abs(fft.ifftn(product))
    peak=np.unravel_index(np.argmax(corr),corr.shape)
    ys=(np.arange(peak[0]-5,peak[0]+6)%corr.shape[0]);xs=(np.arange(peak[1]-5,peak[1]+6)%corr.shape[1])
    valid=np.ones(corr.shape,bool);valid[np.ix_(ys,xs)]=False
    bg=corr[valid]
    return float((corr[peak]-bg.mean())/max(bg.std(),1e-10))
