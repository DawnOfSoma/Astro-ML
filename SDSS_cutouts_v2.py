#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed May 29 15:55:37 2019

@author: osbornct
"""

import astropy
from astroquery.skyview import SkyView
import csv
import numpy as np
from astropy.io import fits
from astropy.io.fits.hdu.hdulist import HDUList
import pandas as pd
from astropy.io import fits

# %%

print('Input')

df = pd.read_csv('0320_final_morphology_catalog_consolidated.txt', sep=' ')

unique_ids = np.unique( df['objid'].values ).astype(np.uint64)

print(list(df))
print(df.shape[0])

gswlc = np.genfromtxt('data/GSWLC-X2.dat')
gswlc_int = np.genfromtxt('data/GSWLC-X2.dat', dtype=np.uint64)
gsw_id = gswlc_int[:,0]
gsw_ra = gswlc[:,5]
gsw_dec = gswlc[:,6]
    

# %%
    
i = 0

images = []
idlist = []
bands = []

for uid in unique_ids:
        
    matchid = np.where(gsw_id == uid)[0]
    
    if matchid.size != 0:
        
        i += 1
        
        matchid = matchid[0]

        RA = str( gsw_ra[matchid] )
        DEC = str( gsw_dec[matchid] )
        position = RA + ' ' + DEC
        
        print(uid, matchid, position)
           
        # surveys will be SDSSg, SDSSu, GALEX Far UV
        
        surveys = ['SDSSr', 'SDSSdr7r', 'SDSSi', 'SDSSdr7i', 'SDSSg', 'SDSSdr7g', 'SDSSz', 'SDSSdr7z']

        for survey in surveys:
            
            try:
                paths = SkyView.get_images(position, survey=survey, pixels='64', 
                                           deedger="skyview.process.Deedger", sampler="LI", 
                                           projection="Tan", coordinates="J2000")
                for path in paths:
                    images.append((path[0].data))
                    idlist.append(uid)
                    bands.append(survey)
                break
            except:
                continue
            
            
# %%

df = pd.DataFrame(
        {
        'objid': idlist,
        'survey': bands,
        'image': images
        }
        )

df.to_json('0320_list_SDSS_cutouts.json')

# %%

testdf = pd.read_json('0320_list_SDSS_cutouts.json')