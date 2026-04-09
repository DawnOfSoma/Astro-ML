# -*- coding: utf-8 -*-
"""
Created on Wed Jun  5 08:29:54 2024

@author: sunlu
"""

import numpy as np
import numpy.random as npr
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import Pipeline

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

df = pd.merge(left=gsw, right=dr16, on='objid', how='left')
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
df['Ab-Av'] = (df['Ab'] - df['Av'] )

df = df[df['redshift_y'] > 0]
df = df[df['flag_sed'] == 0]
df.rename(columns={"petroR50_r": "R50", "petroR90_r": "R90", "redshift_x": "redshift",
                   "modelMag_u": "u", "modelMag_g": "g", "modelMag_r": "r", "modelMag_i": "i", "modelMag_z": "z", 
                   "fracDeV_r": "fracdev"}, 
          inplace=True)

df['AB'] = (df['expAB_r'])
df['AB'][df['fracdev'] > 0.5] = (df['deVAB_r'][df['fracdev'] > 0.5])

print(list(df))
print(df.shape[0])

# %%

# labels_of_interest = ['redshift', 
#                       'mstar', 'sfr', 'ssfr', 
#                       'Afuv', 'Ab', 'Av', 
#                       'Afuv-Av', 'Ab-Av',
#                       'R50', 'R90', 'C', 'fracdev', 
#                       'u', 'g', 'r', 'i', 'z', 
#                       'u-r', 'g-r', 'r-i', 'r-z']

labels_of_interest = ['mstar', 'sfr', 'ssfr',
                      'u', 'g', 'r', 'i', 'z',
                      'u-g', 'u-r', 'u-i', 'u-z',
                      'g-r', 'g-i', 'g-z',
                      'r-i', 'r-z',
                      'i-z',
                      'C', 'R50', 'R90', 'fracdev', 'AB']

features = df[labels_of_interest]

print('Train/test split')

X_train, X_test, Y_train, Y_test = train_test_split(features.drop(labels=['mstar', 'sfr', 'ssfr'], axis=1), features['sfr'],
                                     test_size=0.2, random_state=1994)

scalify = StandardScaler()
X_train = scalify.fit_transform(X_train)
X_test = scalify.transform(X_test)


# %%

print('Modeling')

model = RandomForestRegressor(n_estimators=100, 
                              max_depth=25, 
                              random_state=2211992)

model.fit(X_train, Y_train)

print('RF training accuracy:')
print(model.score(X_train, Y_train))

print('RF test accuracy:')
print(model.score(X_test, Y_test))

# %%

axlow = np.nanmin(Y_test)
axhigh = np.nanmax(Y_test)

brange = [[axlow, axhigh], [axlow, axhigh]]

bins = [100, 100]

plt.scatter(Y_test, model.predict(X_test), s=2, c='b')
#plt.hist2d(Y_test, model.predict(X_test), bins=bins, range=brange, cmap='gray_r')
plt.xlim(axlow, axhigh)
plt.ylim(axlow, axhigh)
plt.plot(np.linspace(axlow, axhigh, 10), np.linspace(axlow,axhigh,10), 'k--', linewidth=2)
plt.xlabel('SFR')
plt.ylabel('SFR predicted')
plt.show()
plt.close()

#plt.scatter(Y_test, model.predict(X_test), s=8, c='b')
plt.hist2d(Y_test, model.predict(X_test), bins=bins, range=brange, cmap='gray_r')
plt.xlim(axlow, axhigh)
plt.ylim(axlow, axhigh)
plt.plot(np.linspace(axlow, axhigh, 10), np.linspace(axlow,axhigh,10), 'k--', linewidth=2)
plt.xlabel('SFR')
plt.ylabel('SFR predicted')
plt.show()
plt.close()

