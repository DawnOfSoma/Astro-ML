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

df = pd.read_csv('DR16_Primary_Galaxies_All_osbornct.csv')
df.rename(columns={'z': 'redshift'}, inplace=True)

print(list(df))
print(df.shape[0])

# %%

print('Features')

features = df[['redshift', 'petroR50_r', 'petroR90_r', 'petroMag_u', 'petroMag_r', 'petroMag_z', 'fracDeV_r']].copy()
features.rename(columns={"petroR50_r": "R50", "petroR90_r": "R90", "petroMag_u": "u", "petroMag_r": "r", "petroMag_z": "z", "fracDeV_r": "fracdev"}, inplace=True)

mask = (features['u'] > 0) & (features['r'] > 0) & (features['z'] > 0) & (features['R90'] > 0) & (features['R50'] > 0)
      
features = features[ mask ]

features['class'] = features['fracdev'] - 0.5
features['class'][features['class'] > 0] = 1
features['class'][features['class'] <= 0] = 0

features['C'] = (features['R90'] / features['R50'])

#features['u-g'] = (features['u'] - features['g'])
features['u-r'] = (features['u'] - features['r'])
#features['u-i'] = (features['u'] - features['i'])
#features['u-z'] = (features['u'] - features['z'])

#features['g-r'] = (features['g'] - features['r'])
#features['g-i'] = (features['g'] - features['i'])
#features['g-z'] = (features['g'] - features['z'])

#features['r-i'] = (features['r'] - features['i'])
features['r-z'] = (features['r'] - features['z'])

#features['i-z'] = (features['i'] - features['z'])

print(list(features))
print(features.shape[0])

# %%

print('Train/test split')

sample_size = 10000
sample_indices = npr.choice(np.arange(0,features.shape[0]), size=sample_size, replace=False)
sample = features.iloc[sample_indices]

X_train, X_test, Y_train, Y_test = train_test_split(sample.drop(labels=['fracdev', 'class'], axis=1), sample['class'],
                                     test_size=0.3, random_state=1994, stratify=sample['class'])

scalify = StandardScaler()
X_train = scalify.fit_transform(X_train)
X_test = scalify.transform(X_test)

Y_train = Y_train.values
Y_test = Y_test.values

# %%

print('Model')

model = RandomForestClassifier(n_estimators=100, 
                              max_depth=10, 
                              random_state=2211992)

model.fit(X_train, Y_train)

print('RF training accuracy:')
print(model.score(X_train, Y_train))

print('RF test accuracy:')
print(model.score(X_test, Y_test))

Y_pred = model.predict(X_test)

unique_labels = np.unique( features['class'] )
cmx = confusion_matrix( Y_test, Y_pred, labels=unique_labels )
df = pd.DataFrame( cmx, columns=unique_labels, index=unique_labels )
df.columns.name = 'prediction'
df.index.name = 'label'
print(df)

# %%

param_grid = [{
     'classify__n_estimators': [10, 100, 1000],
     'classify__max_depth': [None, 10, 25, 50]
     }]

model_pipeline = Pipeline([
    ('classify', RandomForestClassifier(n_estimators=100, 
                                        max_depth=25,
                                        random_state=2211992))
])

grid_search = GridSearchCV(model_pipeline, 
                       param_grid, 
                       cv=3,
                       n_jobs=-1,
                       scoring='accuracy',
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