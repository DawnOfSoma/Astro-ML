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
from sklearn.decomposition import PCA

from scipy.stats import binned_statistic
import matplotlib.pyplot as plt
from matplotlib.ticker import (MultipleLocator, FormatStrFormatter,
                               AutoMinorLocator)

npr.seed(1992)

def print_results(results):
    
    print('BEST PARAMS: {}\n'.format(results.best_params_))
    
    means = results.cv_results_['mean_test_score']
    stds = results.cv_results_['std_test_score']
    for mean, std, params in zip(means, stds, results.cv_results_['params']):
        print('{} (+/-{}) for {}'.format(round(mean,3), round(std*2,3), params))
        
def plot_1to1(X, Y, xlabel, ylabel):
    
    plt.figure(figsize=(4,4))
    plt.scatter(X, Y, s=8, c='b')
    plt.plot(np.linspace(-1, 1, 10), np.linspace(-1,1,10), 'k-', linewidth=1)
    plt.xlabel(xlabel, size=18)
    plt.ylabel(ylabel, size=18)
    medbins = np.arange(start=-0.5, stop=1.1, step=0.1)
    medrange = (-0.5, 1)
    medians, bin_edges, binnumber = binned_statistic(x=X, values=Y, statistic='median', bins=medbins, range=medrange)
    bin_width = (bin_edges[1] - bin_edges[0])
    bin_centers = bin_edges[1:] - bin_width/2
    plt.plot(bin_centers, medians, c='r', linestyle='-', linewidth=2)
    ax = plt.gca() 
    major_xticks = [-0.5, 0.0, 0.5, 1.] 
    ax.set_xticks(major_xticks)
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.xaxis.set_tick_params(direction='in', size=10, top=True, bottom=True, which='major', labelsize=16)
    ax.xaxis.set_tick_params(direction='in', size=4, top=True, bottom=True, which='minor', labelsize=16)
    ax.set_yticks(major_xticks)
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_tick_params(direction='in', size=10, left=True, right=True, which='major', labelsize=16)
    ax.yaxis.set_tick_params(direction='in', size=4, left=True, right=True, which='minor', labelsize=16)
    plt.xlim(-0.5, 1)
    plt.ylim(-0.5, 1)
    ax.set_aspect('equal', 'box')
    td = Y - X
    td = td[td > -99.]
    sigma = 0.5*(np.percentile(td,84)-np.percentile(td,16))
    plt.text(y=0.16, x=0.65, s='$\sigma$ = {}'.format(round(sigma,2)), fontsize=16, transform=ax.transAxes)
    plt.text(y=0.06, x=0.65, s='$\Delta$ = {}'.format(round(np.nanmedian(td),2)), fontsize=16, transform=ax.transAxes)
    #plt.savefig('Plots/analysis/RI_sample/bulgen_1to1_simard_vs_hst.png', bbox_inches='tight') #, format='pdf', dpi=500)
    plt.show()
    plt.close()
    
    return 0

# %%

print('Input')

hst_df = pd.read_csv('0320_final_morphology_catalog_consolidated.txt', sep=' ')
print(list(hst_df))
print(hst_df.shape[0])

sdss_df = pd.read_json('0320_list_SDSS_cutouts.json')
print(list(sdss_df))
print(sdss_df.shape[0])

df = pd.merge(left=hst_df, right=sdss_df, on='objid', how='left')
print(list(df))
print(df.shape[0])

df = df[df['survey'].values.astype(str) != 'nan']

# %%

print('Features')

#'sdss_theta', 'sdss_ellip',

features = df.copy()

#mask = (features['s_n'] > 0)  #(features['simard_n_total'] > 0) & 
#features = features[ mask ]

print(list(features))
print(features.shape[0])

#features['simard_n_total'] = np.log10(features['simard_n_total'])
HST_n = np.log10(features['s_n'].values)
HST_nb = np.log10(features['fb_n'].values)
HST_BT = features['4_BT'].values

SDSS_img = np.array([a for a in features['image'].values])

# augment by rotation
img_rot90 = np.rot90(SDSS_img, 1, (1,2))
img_rot180 = np.rot90(SDSS_img, 2, (1,2))
img_rot270 = np.rot90(SDSS_img, 3, (1,2))

# concatenate
SDSS_img = np.concatenate( (SDSS_img, img_rot90), axis=0 )
SDSS_img = np.concatenate( (SDSS_img, img_rot180), axis=0 )
SDSS_img = np.concatenate( (SDSS_img, img_rot270), axis=0 )
# duplicate y-values
HST_n = np.tile( HST_n, 4 )
HST_nb = np.tile( HST_nb, 4 )

# flatten and normalize
SDSS_img = SDSS_img.reshape((SDSS_img.shape[0], -1))
for i in range(0,SDSS_img.shape[0]):
    SDSS_img[i] /= np.nansum(SDSS_img[i])
    
# %%

plot_1to1(np.log10(features['fb_n'].values), np.log10(features['simard_nb'].values), 'log $n_{bulge}$ (HST)', 'log $n_{bulge}$ (SDSS)')
    
# %%

# reduce dimensionality via PCA

PCA_dims = PCA()
threshold = 0.95
PCA_dims.fit(SDSS_img)
cumsum = np.cumsum(PCA_dims.explained_variance_ratio_)
d = np.argmax(cumsum >= threshold) + 1
print(d, 'components with threshold', threshold)
PCA_model = PCA(n_components=d)
SDSS_img = PCA_model.fit_transform(SDSS_img)

# %%

print('Train/test split')

X_train, X_test, Y_train, Y_test = train_test_split(SDSS_img, HST_nb,
                                     test_size=0.2, random_state=1994)

scalify = StandardScaler()
X_train = scalify.fit_transform(X_train)
X_test = scalify.transform(X_test)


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

"""plt.scatter(Y_test, model.predict(X_test), s=8, c='b')
plt.xlim(-0.5, 1)
plt.ylim(-0.5, 1)
plt.plot(np.linspace(-1, 1, 10), np.linspace(-1,1,10), 'k--', linewidth=2)
plt.xlabel('HST log n')
plt.ylabel('HST log n, Predicted')
plt.show()
plt.close()"""

# %%

plot_1to1(Y_test, model.predict(X_test), 'log $n_{bulge}$ (HST)', 'log $n_{bulge}$ (Model)')
    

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