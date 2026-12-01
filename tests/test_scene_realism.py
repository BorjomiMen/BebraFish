"""Axis conventions and noise correlation for the exploratory realism trial."""
import unittest
import numpy as np
from training.plane20.photometry import correlated_noise,effective_blur


class RealismTests(unittest.TestCase):
    def test_vertical_blur_is_native_x_and_preserves_flux(self):
        signal=np.zeros((129,129));signal[64,64]=100
        result=effective_blur(signal,.4,1.8,np.full(signal.shape,.5))
        y,x=np.indices(signal.shape)
        vx=np.sum(result*(x-64)**2)/result.sum();vy=np.sum(result*(y-64)**2)/result.sum()
        self.assertGreater(vx,vy*4)
        self.assertAlmostEqual(result.sum(),100,places=7)
        self.assertTrue((result>=0).all())

    def test_correlated_noise_unit_variance_and_requested_correlation(self):
        noise,fraction=correlated_noise((768,768),123)
        self.assertGreater(fraction,0);self.assertLess(fraction,1)
        self.assertAlmostEqual(noise.std(),1,delta=.01)
        for a,b in [(noise[:-1],noise[1:]),(noise[:,:-1],noise[:,1:])]:
            self.assertAlmostEqual(np.corrcoef(a.ravel(),b.ravel())[0,1],.265,delta=.015)
        same,_=correlated_noise(noise.shape,123)
        np.testing.assert_array_equal(noise,same)
