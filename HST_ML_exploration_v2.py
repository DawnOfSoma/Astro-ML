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

# %%

param_grid = [{
     'classify__n_estimators': [10, 100, 1000],
     'classify__max_depth': [None, 10, 25, 50]
     }]

model_pipeline = Pipeline([
    ('classify', RandomForestRegressor(n_estimators=100, 
                                        max_depth=25,
                                        random_state=2211992))
])

grid_search = GridSearchCV(model_pipeline, 
                       param_grid, 
                       cv=3,
                       n_jobs=-1,
                       scoring='r2',
                       verbose=1,
                       return_train_score=True)
 
grid_res = grid_search.fit(X_train, Y_train)

print('Grid search CV complete')

# description of the best performing object, a pipeline in our case.
print( grid_res.best_estimator_ )
print( grid_res.cv_results_['params'][grid_res.best_index_] )
# the highscore during the search
print( grid_res.best_score_ )

print_results(grid_search)