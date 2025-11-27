# %%
from joblib import Parallel, delayed

from RNN_lib import CustomRNN, K_bit_flip_flop, train
from dcdt_extended import DCDT
from dmt import DMT

import torch
import torch.nn as nn
from os.path import isfile
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt

import os

import gc
torch.cuda.empty_cache()
gc.collect()

# Define the number of epochs and batch size
num_epochs = 5000
batch_size = 50
alpha = 0.5
num_exp = 10;

cluster_name = 'bobby'

if cluster_name == 'bobby':
    n_processes = 100
elif cluster_name == 'harold':
    # harold
    n_processes = 50
elif cluster_name == 'mehmet':
    n_processes = 30
elif cluster_name == 'baris_test':
    num_epochs = 5
    n_processes = 1
    cluster_name = 'mehmet'

optims = ['adam', 'sgd']


if cluster_name == 'bobby':
    hidden_all = np.logspace(1, 4, 13)[-2:].astype(int)
elif cluster_name == 'harold':
    # harold
    hidden_all = np.logspace(1, 4, 13)[7:-2].astype(int)
elif cluster_name == 'mehmet':
    # mehmet
    hidden_all = np.logspace(1, 4, 13)[:7].astype(int)

# task_name = 'flipflop'
task_name = 'dcdt'
# task_name = 'dmt'

lr_all = np.logspace(-5,-1, 5).round(6)

def train_model(exp_idx, lr, hidden, device='cuda', optim='adam'):
    print(f'{exp_idx}, {lr}, {hidden}, {device}')

    if os.path.isfile(f'model_idx-{exp_idx}_lr-{lr}_hid-{hidden}_optim-{optim}_task-{task_name}.pt'):
        return

    # Define the device
    device = torch.device(device)

    if task_name == 'flipflop':
        # Define the model and task
        model = CustomRNN(input_dims=3, hidden_dims=hidden, output_dims=3, alpha=alpha, device=device)
        task = K_bit_flip_flop(K=3)
    elif task_name == 'dcdt':
        model = CustomRNN(input_dims=2, hidden_dims=hidden, output_dims=2, alpha=alpha, device=device)
        task = DCDT(128, k=2, input_interval=0.03, delay_interval=0.2, reaction_interval=0.05, post_reaction_interval=0., delta_t=5e-3)
    elif task_name == 'dmt':
        model = CustomRNN(input_dims=2, hidden_dims=hidden, output_dims=1, alpha=alpha, device=device)
        task = DMT(128, k=2, input_interval=0.03, delay_interval=0.2, second_delay_interval=0., reaction_interval=0.05, post_reaction_interval=0., delta_t=5e-3)

    # Define the loss function and optimizer
    criterion = nn.MSELoss()
    if optim == 'adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    else:
        optim = 'sgd'
        optimizer = torch.optim.SGD(model.parameters(), lr=lr)

    # sched = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=num_epochs, verbose=False)
    sched=None

    # run the training loop, loss at the end should be around 0.07
    model, train_losses, lr_list = train(model, task, num_epochs, batch_size, device, optimizer,
                                    sched=sched, criterion=criterion, regularizer=None)
    
    np.savez(f'loss_idx-{exp_idx}_lr-{lr}_hid-{hidden}_optim-{optim}_task-{task_name}.npz', losses = train_losses, hidden=hidden, lr=lr, optim=optim)
    torch.save(model.state_dict(), f'model_idx-{exp_idx}_lr-{lr}_hid-{hidden}_optim-{optim}_task-{task_name}.pt')


def generate_jobs(num_exp, lr_all, hidden_all, optims):
    jobs = []
    cuda_idx = 0

    for optim in optims:
        for k in reversed(range(hidden_all.shape[0])):
            for j in reversed(range(lr_all.shape[0])):
                for exp_idx in (range(num_exp)):    
                    
                    if torch.cuda.is_available() and cluster_name != 'mehmet':
                        if cluster_name == 'bobby':
                            gpu_id = cuda_idx % 4 # 0..3
                        elif cluster_name == 'harold':
                            # harold
                            gpu_id = cuda_idx % 2 # 0..3

                        device = f"cuda:{gpu_id}"
                    else:
                        device='cpu'

                    lr = lr_all[j]
                    hidden = hidden_all[k]
                    
                    if not os.path.isfile(f'model_idx-{exp_idx}_lr-{lr}_hid-{hidden}_optim-{optim}_task-{task_name}.pt'):
                        cuda_idx += 1

                    jobs.append(delayed(train_model)(exp_idx, lr, hidden, device, optim))
    return jobs

results = Parallel(n_jobs=n_processes)(generate_jobs(num_exp, lr_all, hidden_all, optims))
