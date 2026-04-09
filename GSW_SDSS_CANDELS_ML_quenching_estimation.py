# -*- coding: utf-8 -*-
"""
Created on Wed Jun  5 08:29:54 2024

@author: sunlu
"""

import numpy as np
import numpy.random as npr
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans

from astropy.cosmology import WMAP9 as cosmo
import astropy.units as u

import matplotlib.pyplot as plt

npr.seed(1992)

def print_results(results):
    
    print('BEST PARAMS: {}\n'.format(results.best_params_))
    
    means = results.cv_results_['mean_test_score']
    stds = results.cv_results_['std_test_score']
    for mean, std, params in zip(means, stds, results.cv_results_['params']):
        print('{} (+/-{}) for {}'.format(round(mean,3), round(std*2,3), params))

# %%

print('Input')

dr16 = pd.read_csv('DR16_Primary_Galaxies_All_osbornct.csv')
dr16.rename(columns={'z': 'redshift'}, inplace=True)
dr16.rename(columns={'objID': 'objid'}, inplace=True)

print(list(dr16))
print(dr16.shape[0])

# %%

gsw = pd.read_csv('GSWLC/GSW_M2.csv')

print(list(gsw))
print(gsw.shape[0])

# %%

simard = pd.read_csv('data/Simard_DR16_objids_with_n_osbornct.csv')
simard.drop(labels=['objID', 'dr7objid'], axis=1, inplace=True)
simard.rename(columns={"dr8objid": "objid"}, inplace=True)

# %%

df = pd.merge(left=gsw, right=dr16, on='objid', how='left')
df = df.drop_duplicates('objid')

df = pd.merge(left=df, right=simard, on='objid', how='left')
df = df.drop_duplicates('objid')

df['C'] = (df['petroR90_r'] / df['petroR50_r'])
df['u-g'] = (df['modelMag_u'] - df['modelMag_g'])
df['u-r'] = (df['modelMag_u'] - df['modelMag_r'])
df['u-i'] = (df['modelMag_u'] - df['modelMag_i'])
df['u-z'] = (df['modelMag_u'] - df['modelMag_z'])

df['g-r'] = (df['modelMag_g'] - df['modelMag_r'])
df['g-i'] = (df['modelMag_g'] - df['modelMag_i'])
df['g-z'] = (df['modelMag_g'] - df['modelMag_z'])

df['r-i'] = (df['modelMag_r'] - df['modelMag_i'])
df['r-z'] = (df['modelMag_r'] - df['modelMag_z'])

df['i-z'] = (df['modelMag_i'] - df['modelMag_z'])

df['ssfr'] = (df['sfr'] - df['mstar'] )

df['Afuv-Av'] = (df['Afuv'] - df['Av'] )
df['Afuv-Ab'] = (df['Afuv'] - df['Ab'] )
df['Ab-Av'] = (df['Ab'] - df['Av'] )

df = df[df['redshift_y'] > 0]
df = df[df['flag_sed'] == 0]
df.rename(columns={"petroR50_r": "R50", "petroR90_r": "R90", "redshift_x": "redshift",
                   "modelMag_u": "u", "modelMag_g": "g", "modelMag_r": "r", "modelMag_i": "i", "modelMag_z": "z", 
                   "fracDeV_r": "fracdev"}, 
          inplace=True)

df['R50_kpc'] = ( df['R50'] / cosmo.arcsec_per_kpc_proper(df['redshift'].values) / u.kpc * u.arcsec )
df['sigmaSFR'] = (df['sfr'] - np.log10(df['R50_kpc']))

print(list(df))
print(df.shape[0])

# %%

midz = pd.read_csv('candels/0306_2023_midz_wFang.csv', usecols=['z', 'logSFR', 'logM', 'R12_ell_H', 'gfit_n_h'])
highz = pd.read_csv('candels/0306_2023_highz_wFang.csv', usecols=['z', 'logSFR', 'logM', 'R12_ell_H', 'gfit_n_h'])

candels = pd.concat([midz, highz])

candels.rename(columns={"z": "redshift",
                   "R12_ell_H": "R50",
                   "logM": "mstar",
                   "logSFR": "sfr",
                   "gfit_n_h": "n"
                   }, 
          inplace=True)

candels['ssfr'] = (candels['sfr'] - candels['mstar'])
candels['R50_kpc'] = (candels['R50'] / cosmo.arcsec_per_kpc_proper(candels['redshift'].values) / u.kpc * u.arcsec)
candels['sigmaSFR'] = (candels['sfr'] - np.log10(candels['R50_kpc']))

# %%

labels_of_interest = ['redshift', 'mstar', 'ssfr', 'sfr', 'sigmaSFR', 'n', 'R50_kpc']

sdss_features = df.copy()
sdss_features = sdss_features[sdss_features['mstar'] > 10]
sdss_features = sdss_features[sdss_features['R50_kpc'] > 0]
sdss_features = sdss_features[sdss_features['n'] > 0]

#sample_indices = npr.choice(sdss_features.index, replace=False, size=3000)
sdss_features = sdss_features.sample(n=1000)
sdss_features = sdss_features[labels_of_interest]

plt.scatter(sdss_features['mstar'], sdss_features['ssfr'], s=2, c='b')
plt.xlim(7.5, 13)
plt.ylim(-14, -7.8)
plt.axhline(-10.8, linewidth=2, color='g')
plt.axhline(-11.8, linewidth=2, color='r')
plt.xlabel('Mstar')
plt.ylabel('sSFR')
plt.show()
plt.close()

features = candels.copy()
features = features[features['mstar'] > 10]
features = features[features['R50_kpc'] > 0]
features = features[features['n'] > 0]
features = features[labels_of_interest]

features = pd.concat([features, sdss_features])
all_redshifts = features['redshift'].values
features = features.drop(labels=['redshift'], axis=1)

scalify = MinMaxScaler()
features_scaled = scalify.fit_transform(features)

# %%

ncl = []
inertia = []

for n_clusters in range(2, 30):
    
    cluster_model = KMeans(n_clusters=n_clusters, max_iter=1000, tol=1e-3, n_init='auto', init='k-means++', random_state=19941992)
    cluster_model.fit( features_scaled )
    
    ncl.append(n_clusters)
    inertia.append(cluster_model.inertia_)
    
plt.plot(ncl, inertia)
plt.show()
plt.close()


# %%

brange = [[7.5, 13], [-14, -7.8]]
bins = [100, 100]

cluster_model = KMeans(n_clusters=3, max_iter=1000, tol=1e-3, n_init='auto', init='k-means++', random_state=19941992)
cluster_model.fit( features_scaled )
cluster_labels = cluster_model.labels_

plt.scatter(features['mstar'][all_redshifts > 0.5], features['ssfr'][all_redshifts > 0.5], s=2, c='b')
plt.xlim(7.5, 13)
plt.ylim(-14, -7.8)
plt.axhline(-10, linewidth=2, color='r', linestyle='--')
#plt.axhline(-10.8, linewidth=2, color='r')
plt.xlabel('Mstar')
plt.ylabel('sSFR')
plt.show()
plt.close()

plt.scatter(features['mstar'][all_redshifts < 0.5], features['ssfr'][all_redshifts < 0.5], s=2, c='b')
plt.xlim(7.5, 13)
plt.ylim(-14, -7.8)
#plt.axhline(-10, linewidth=2, color='r', linestyle='--')
plt.axhline(-10.8, linewidth=2, color='r')
plt.xlabel('Mstar')
plt.ylabel('sSFR')
plt.show()
plt.close()

# Look at real label stats for each cluster

for cluster_id in np.unique(cluster_labels):
    
    cluster_mstar = features['mstar'].values[ cluster_labels == cluster_id ]
    cluster_ssfr = features['ssfr'].values[ cluster_labels == cluster_id ]
    cluster_n = features['n'].values[ cluster_labels == cluster_id ]
    cluster_redshifts = all_redshifts[ cluster_labels == cluster_id ]
    
    """plt.scatter(cluster_mstar, cluster_ssfr, s=2, c='b')
    #plt.hist2d(cluster_mstar, cluster_ssfr, bins=bins, range=brange, cmap='gray_r')
    plt.xlim(7.5, 13)
    plt.ylim(-14, -7.8)
    plt.axhline(-10, linewidth=2, color='r', linestyle='--')
    plt.axhline(-10.8, linewidth=2, color='r')
    plt.xlabel('Mstar')
    plt.ylabel('sSFR')
    plt.title('Cluster {}'.format(cluster_id+1))
    plt.show()
    plt.close()"""
    
    """plt.hist(cluster_n, bins=100)
    plt.title('Cluster {}'.format(cluster_id+1))
    plt.show()
    plt.close()"""
    
    plt.scatter(cluster_mstar[cluster_redshifts > 0.5], cluster_ssfr[cluster_redshifts > 0.5], s=2, c='b')
    #plt.hist2d(cluster_mstar, cluster_ssfr, bins=bins, range=brange, cmap='gray_r')
    plt.xlim(7.5, 13)
    plt.ylim(-14, -7.8)
    plt.axhline(-10, linewidth=2, color='r', linestyle='--')
    #plt.axhline(-10.8, linewidth=2, color='r')
    plt.xlabel('Mstar')
    plt.ylabel('sSFR')
    plt.title('Cluster {}, z > 0.5'.format(cluster_id+1))
    plt.show()
    plt.close()
    
    """plt.hist(cluster_n[cluster_redshifts > 0.5], bins=100)
    plt.title('Cluster {}, z > 0.5'.format(cluster_id+1))
    plt.show()
    plt.close()"""
    
    plt.scatter(cluster_mstar[cluster_redshifts < 0.5], cluster_ssfr[cluster_redshifts < 0.5], s=2, c='b')
    #plt.hist2d(cluster_mstar, cluster_ssfr, bins=bins, range=brange, cmap='gray_r')
    plt.xlim(7.5, 13)
    plt.ylim(-14, -7.8)
    #plt.axhline(-10, linewidth=2, color='r', linestyle='--')
    plt.axhline(-10.8, linewidth=2, color='r')
    plt.xlabel('Mstar')
    plt.ylabel('sSFR')
    plt.title('Cluster {}, z < 0.5'.format(cluster_id+1))
    plt.show()
    plt.close()
    
    """plt.hist(cluster_n[cluster_redshifts < 0.5], bins=100)
    plt.title('Cluster {}, z < 0.5'.format(cluster_id+1))
    plt.show()
    plt.close()"""

