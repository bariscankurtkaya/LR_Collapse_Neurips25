# %%
from RNN_lib import CustomRNN, K_bit_flip_flop, train
import torch
import torch.nn as nn
from os.path import isfile
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt

import gc
torch.cuda.empty_cache()
gc.collect()

# Define the number of epochs and batch size
num_epochs = 2000
batch_size = 50
alpha = 0.5
num_exp = 5;

hidden_all = np.array([500,1000,3000,5000]).astype(int)
lr_all = np.array([1,1e-1,1e-2])

losses = np.zeros([num_exp,lr_all.shape[0],hidden_all.shape[0],num_epochs])

for i in (range(num_exp)):
    plt.title(i)
    plt.show()
    for j in reversed(range(lr_all.shape[0])):
        for k in reversed(range(hidden_all.shape[0])):
            lr = lr_all[j]
            hidden = hidden_all[k]
           
            # Define the device
            device = torch.device("cuda")

            # Define the model and task
            model = CustomRNN(input_dims=3, hidden_dims=hidden, output_dims=3, alpha=alpha, device=device)
            task = K_bit_flip_flop(K=3)

            # Define the loss function and optimizer
            criterion = nn.MSELoss()
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)
            sched = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=num_epochs, verbose=False)

            # run the training loop, loss at the end should be around 0.07
            model, train_losses, lr = train(model, task, num_epochs, batch_size, device, optimizer,
                                            sched=sched, criterion=criterion, regularizer=None)
            losses[i,j,k,:] = train_losses.copy()
            plt.semilogy(train_losses,label = hidden)
            
        plt.legend()
        plt.title(lr[0])
        plt.ylim([1e-3,1])
        plt.show()
        
np.savez('learning_trajectories.npz',losses = losses,hidden_all=hidden_all,lr_all = lr_all)
    