# -*- coding: utf-8 -*-
"""
Created on Fri May 24 12:51:40 2024

@author: sunlu
"""

import numpy as np
import numpy.random as npr
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

import matplotlib.pyplot as plt

npr.seed(1992)

# %%

print('Input')

df = pd.read_csv('0320_final_morphology_catalog_consolidated.txt', sep=' ')
#df.rename(columns={'z': 'redshift'}, inplace=True)

print(list(df))
print(df.shape[0])

# %%

print('Features')

#'sdss_theta', 'sdss_ellip',

features = df[['simard_n_total', 'simard_BTn4', 'simard_rad_total', 'sdss_theta', 'sdss_ellip', 'n4diskReff', 'n4bulgeReff', 'simard_nb', 'simard_BTnf', 'frac_dev', 's_n']].copy()
#features.rename(columns={"petroRad_r": "size", "petroR50_r": "R50", "petroR90_r": "R90", "petroMag_u": "u", "petroMag_g": "g", "petroMag_r": "r", "petroMag_i": "i", "petroMag_z": "z", "fracDeV_r": "fracdev"}, inplace=True)

mask = (features['simard_n_total'] > 0) & (features['simard_rad_total'] > 0) & (features['simard_BTn4'] >= 0) & (features['n4diskReff'] > 0) & (features['n4bulgeReff'] > 0) & (features['simard_BTnf'] >= 0) & (features['simard_nb'] > 0) 
features = features[ mask ]

print(list(features))
print(features.shape[0])

features['simard_n_total'] = np.log10(features['simard_n_total'])
features['s_n'] = np.log10(features['s_n'])

# %%

print('Train/test split')

X_train, X_test, Y_train, Y_test = train_test_split(features.drop(labels=['s_n'],axis=1), features['s_n'],
                                     test_size=0.3, random_state=1994)

"""scalify = StandardScaler()
X_train = scalify.fit_transform(X_train)
X_test = scalify.transform(X_test)"""


# %%

print('Model')

model = RandomForestRegressor(n_estimators=100, 
                              max_depth=25, 
                              random_state=2211992)

model.fit(X_train, Y_train)

print('RF training accuracy:')
print(model.score(X_train, Y_train))

print('RF test accuracy:')
print(model.score(X_test, Y_test))

# %%

plt.scatter(X_test['simard_n_total'], Y_test, s=8, c='b')
plt.xlim(-0.5, 1)
plt.ylim(-0.5, 1)
plt.plot(np.linspace(-1, 1, 10), np.linspace(-1,1,10), 'k--', linewidth=2)
plt.xlabel('SDSS log n')
plt.ylabel('HST log n')
plt.show()
plt.close()

plt.scatter(X_test['simard_n_total'], model.predict(X_test), s=8, c='b')
plt.xlim(-0.5, 1)
plt.ylim(-0.5, 1)
plt.plot(np.linspace(-1, 1, 10), np.linspace(-1,1,10), 'k--', linewidth=2)
plt.xlabel('SDSS log n')
plt.ylabel('HST log n, Predicted')
plt.show()
plt.close()