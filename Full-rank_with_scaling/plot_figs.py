#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jan  2 00:10:46 2025

@author: dinc
"""

import numpy as np
import matplotlib.pyplot as plt


def downsample_2d(array, direction='columns', step=10):
    """
    Downsample a 2D array along a specified direction by averaging values within the specified step.

    Parameters:
        array (numpy.ndarray): Input 2D array.
        direction (str): Direction to downsample, 'rows' or 'columns'.
        step (int): Step size for downsampling (e.g., 2 means average every 2 rows/columns).

    Returns:
        numpy.ndarray: Downsampled 2D array with averaged values.
    """
    if direction not in ('rows', 'columns'):
        raise ValueError("Direction must be 'rows' or 'columns'.")

    if step < 1:
        raise ValueError("Step size must be at least 1.")

    if direction == 'rows':
        return np.mean(array.reshape(array.shape[0] // step, step, array.shape[1]), axis=1)
    elif direction == 'columns':
        return np.mean(array.reshape(array.shape[0], array.shape[1] // step, step), axis=2)

f = np.load('learning_trajectories.npz')

losses = f['losses']
hidden_all=f['hidden_all']
lr_all = f['lr_all']

lr =0
met = losses[:,lr,:,:]

prop_cycle = plt.rcParams['axes.prop_cycle']
colors = prop_cycle.by_key()['color']

x = np.linspace(1,5000,500);

for i in range(5):
    temp = downsample_2d(met[:,i,:]);
    plt.errorbar(x,np.mean(temp,0),temp.std(0)/np.sqrt(20),
                 color = colors[i],linewidth = 1,label = hidden_all[i],errorevery = 5)
        

plt.yscale('log')
plt.legend()
plt.ylim([1e-2,2])
plt.savefig('large_lr.pdf')


#%%


lr =1
met = losses[:,lr,:,:]

prop_cycle = plt.rcParams['axes.prop_cycle']
colors = prop_cycle.by_key()['color']

x = np.linspace(1,5000,500);

for i in range(5):
    temp = downsample_2d(met[:,i,:]);
    plt.errorbar(x,np.mean(temp,0),temp.std(0)/np.sqrt(20),
                 color = colors[i],linewidth = 1,label = hidden_all[i],errorevery = 5)
        

plt.yscale('log')
plt.legend()
plt.ylim([1e-2,2])
plt.savefig('small_lr.pdf')
