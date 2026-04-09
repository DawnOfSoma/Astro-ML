#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed May 29 15:55:37 2019

@author: osbornct
"""

import astropy
from astroquery.skyview import SkyView
import csv
import numpy
from astropy.io import fits
from astropy.io.fits.hdu.hdulist import HDUList

def main():
    
    #SkyView.list_surveys()
    #larger_list = [868, 926, 937] # Cutout IDs that need to be larger
    
    sample = numpy.loadtxt('0909_GSWLC-X2_extraMD_sample.csv', skiprows=1, delimiter=',')
    
    for row in sample:
            
        ID = int(row[0])
        RA = str(row[6])
        DEC = str(row[7])
        position = RA + ' ' + DEC
           
        # surveys will be SDSSg, SDSSu, GALEX Far UV
            
        print(ID)
        
        if ID >= 1385: # No images for 1063?
            
            paths = SkyView.get_images(position, survey=['SDSSu', 'SDSSg', 'SDSSr'], pixels='700')
        
            filters = ['u', 'g', 'r']
            
            i = 0
        
            for path in paths:
            
                path.writeto('cutouts/{}/{}_{}.fits'.format(filters[i], ID, filters[i]), overwrite=True)
            
                i = i + 1

if __name__=="__main__":
    main()