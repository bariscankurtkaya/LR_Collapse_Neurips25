
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from joblib import Parallel, delayed
import os, gc
import torch.nn.functional as F
import time

class RNN(nn.Module):
    def __init__(self, input_dim, K, hidden_dim, output_dim, alpha, seed,device):
        super().__init__()
        torch.manual_seed(seed)
        self.input_dim = input_dim
        self.K = K
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.alpha = alpha
        self.device = device
        
        self.m = nn.Parameter(torch.normal(0,1,(self.hidden_dim,self.K)))
        self.n = nn.Parameter(torch.normal(0,1,(self.K,self.hidden_dim)))
        nn.init.xavier_normal_(self.m)
        nn.init.xavier_normal_(self.n)
        
        self.W_in = nn.Parameter(torch.normal(0,1,(self.input_dim,self.hidden_dim)))
        self.W_out = nn.Parameter(torch.normal(0,1,(self.K,self.output_dim)))
        self.to(self.device)
            
    def forward_latent(self,x,k,a):
        
        kappas_list = []
        outputs_list = []
        for t in range(x.shape[1]):
            k = (1-a)*k + a*(self.n @ torch.tanh(self.m @ k +  (x[:,t,:]@self.W_in).T)/self.hidden_dim )
            kappas_list.append(k.T) ## k has shape of (K x Batch). Taking the transpose will make it (B x K)
            o = k.T @ self.W_out     # k has shape of (K x Batch).  Taking the transpose will make it (B x K)
            outputs_list.append(o)
            
        K = torch.stack(kappas_list,dim=1)
        O = torch.stack(outputs_list,dim=1)
        return K,O
    
    


from abc import ABC, abstractmethod

class Task(ABC):
    def __init__(self, root:str, version: str, duration: float, delta_t: float, num_trials: int, *args, **kwargs):
        self.root = root
        self.version = str.lower(version)
        self.duration = duration
        self.delta_t = delta_t
        self.num_trials = num_trials
        self.data = self._generate_dataset()
    
    @abstractmethod
    def _generate_dataset(self):
        """Generate the dataset for the task."""
        pass
    
    @abstractmethod
    def _check_input_validity(self):
        """ Check if the input values are valid. """
        pass
    
    @abstractmethod
    def _discretize_input(self):
        """ Discretize the input here """
        pass
    
    @abstractmethod
    def visualize_task(self):
        """Visualize the task with a plot"""
        pass
    
    @abstractmethod
    def __getitem__(self, index: int):
        """Get the item at the given index.
        Args:
            index (int): index of the item to retrieve
        """
        pass
    
# Always add if __name__ == "main" block to visualize the task

class KBitflipflop(Task):
    def __init__(self, root:str ='', version:str ='vanilla', 
                 duration:float = 500, delta_t:float = 2, 
                 num_trials:int = 100, seed:int = 0, expected_flips:int = 1 , 
                 input_duration:int = 20, K_bit:int = 3, low_period:float = 2,
                 high_period:float = 5, decay_time:int = 5, output_delay:float = 0,
                 initial_silence:int = 50, add_noise:bool = False, 
                 noise_scale:float = 0.02, *args, **kwargs):
        
        self.seed = seed
        np.random.seed(self.seed)
        
        # Assigning input parameters
        self.expected_flips = expected_flips
        self.input_duration = input_duration
        self.K_bit = K_bit
        self.low_period = low_period
        self.high_period = high_period
        self.decay_time = decay_time
        self.initial_silence = initial_silence
        self.output_delay = output_delay
        self.add_noise = add_noise
        
        # Assigning noise scale
        if self.add_noise:
            self.noise_scale = noise_scale
        else:
            self.noise_scale = 0
            
        # Storing available versions
        self.available_versions = {"vanilla", "decay", "frequency"}
        
        # Determining input and output dims
        self.input_dims = K_bit
        self.output_dims = K_bit
        
        super().__init__(root, version, duration, delta_t, num_trials)
        if self.root !='':
            np.savez(self.root, inputs = self.data[0],outputs = self.data[1]);
        
    def _generate_dataset(self):
        self._discretize_input()
        self._check_input_validity()
        return self.gen_batch(self.num_trials)
    
    def get_input_output_dims(self):
        return self.input_dims, self.output_dims

    def _discretize_input(self):
        self.T = int(self.duration // self.delta_t)
        self.input_discrete = int(self.input_duration // self.delta_t)
        self.prob_flip = (self.expected_flips * self.delta_t) / 100
        self.output_delay_discrete = int(self.output_delay // self.delta_t)
        self.initial_silence_discrete = int(self.initial_silence // self.delta_t)
        
    def _check_input_validity(self):
        assert (self.version in self.available_versions), "Undefined version."
        assert (1 >= self.prob_flip >= 0), "Probability of flipping per discrete time point must be between 0-1. Decrease expected flipping or delta_t."
        assert (self.input_duration >= self.delta_t), "Input duration must be greater than sampling rate!"
        assert (self.K_bit > 0), "K_bit must be a positive integer."
        assert (0 <= self.low_period < self.high_period), "Low period must be less than high period and non-negative."
        assert (self.initial_silence_discrete >= 0 and self.initial_silence_discrete <= self.T), "Initial silence must be non-negative and within the duration limits."
        assert (self.decay_time > 0), "Decay time must be positive."
        assert (self.seed >= 0), "Seed must be non-negative."
    
    def __getitem__(self, index: int):
        return self.data[0][index],self.data[1][index]
    
    
    def gen_input_output(self):
        # Calculate how many flips will occur in total for the task
        max_flips = (self.T-self.input_discrete) // self.input_discrete
        # For each channel, determine the times where flips can occur
        flip_intervals = np.arange(0, self.T-self.input_discrete, self.input_discrete)

        inputs = np.zeros((self.T, self.input_dims))
        outputs = np.zeros((self.T, self.output_dims))

        for K in range(self.K_bit):
            # Determine the number of flips for this channel
            num_flips = np.minimum(max_flips, np.random.binomial(self.T, self.prob_flip))
            if num_flips > 0:
                
                # Randomly select the flip start times without replacement to avoid overlap
                flip_starts = np.random.choice(flip_intervals, size=num_flips, replace=False)
                # Randomly determine the sign of the flip
                flip_signs = np.random.choice([-1, 1], size=num_flips)
                # Set the inputs for the duration of each flip
                for start, sign in sorted(zip(flip_starts, flip_signs), key=lambda x: x[0]):
                    if start < self.initial_silence_discrete:
                        continue
                    if self.version in {"vanilla","decay"}:
                        inputs[start:start + self.input_discrete, K] = sign
                    elif self.version == "frequency":
                        x = np.linspace(0,self.input_duration,self.input_discrete)
                        if sign>0:
                            inputs[start:start + self.input_discrete, K] = np.sin(x*np.pi*2/self.low_period)
                        else:
                            inputs[start:start + self.input_discrete, K] = np.sin(x*np.pi*2/self.high_period)
                            
                    # Add noise here
                    if self.add_noise:
                        for i in range(self.input_dims):
                            noise = np.random.normal(0, self.noise_scale, self.T)  # Generate noise
                            inputs[:, i] += noise
                    
                    if self.version in {"vanilla","frequency"}:
                        outputs[start+self.output_delay_discrete:, K] = sign
                    elif self.version == "decay":
                        output_start_point = start + self.output_delay_discrete
                        output_end_point = output_start_point + self.input_discrete
                        outputs[output_start_point:output_end_point, K] = sign
                        x = np.linspace(0,(self.T-start-self.input_discrete)//self.delta_t,self.T-start-self.input_discrete)
                        outputs[start+self.input_discrete:, K] = sign*np.exp(-x/self.decay_time)

        return inputs, outputs

    def gen_batch(self, batch_size):
        inputs = np.zeros((batch_size, self.T, self.input_dims))
        outputs = np.zeros((batch_size, self.T, self.output_dims))
        
        for batch in range(batch_size):
            inputs[batch], outputs[batch] = self.gen_input_output()
            
        return inputs, outputs

    def visualize_task(self, figsize=(10, 6), show_legend:bool=True):
        inputs, outputs = self.data
        inputs = np.squeeze(inputs[0,:,:])
        outputs = np.squeeze(outputs[0,:,:])
        # plot each dimension seperated in the y-axis so you can tell them apart
        # make a matrix to add to the k_bit_trial_in to make the plot
        # so that each dimension is plotted in an offset y-axis
        
        try:
            y_offset = np.arange(inputs.shape[1]) * 2.5
            y_offset = np.tile(y_offset, (inputs.shape[0], 1))
        except:
            y_offset = 0
            
        x_vals = np.linspace(0,self.duration, inputs.shape[0])
        
        # Create the figure with the specified figsize
        plt.figure(figsize=figsize)
    
        # now plot
        plt.plot(x_vals, inputs + y_offset, color="k")
        plt.title("input and output for the first trial")
        # now do the same thing for the output, keeping the same y_offset and colors as the input
        # make it a slashed line, and set the colors to be the same colors as the inputs in every dimension
        # so we should have three different colors
        plt.plot(x_vals, outputs + y_offset, linestyle = "--", color="r")

        # replace the y-axis labels with the input dimension names
        try:
            plt.yticks(np.arange(inputs.shape[1]) * 2.5, ["dim " + str(i) for i in range(inputs.shape[1])])
        except:
            plt.ylabel('Dim 0')
             
        if show_legend:
            # make a legend that has dotted red line for the output and black line for the input
            plt.legend(["input", "output"],bbox_to_anchor=(1.3, 0.8), loc="right")
            # change the legend bar for the output to be a dotted line, and red
            plt.gca().get_legend().get_lines()[1].set_linestyle("--")
            plt.gca().get_legend().get_lines()[1].set_color("r")
            
        # set the x-axis
        plt.xlabel("Time (ms)")
        plt.show()
 

K = 1

"Seeds"
for default_seed in range(5):
    for lr in [1e-2,1e-1]:
        for hidden_dim in ([1000,3000,5000,10000,30000,100000]):
            os.makedirs(f"result/seed_{default_seed}/hidden_dim_{hidden_dim}/", exist_ok=True)
            np.random.seed(default_seed)
            torch.manual_seed(default_seed)
            
            
            """Task generation"""
            kwargs = {"version":"vanilla",
                      "duration":900,
                      "num_trials": 100,
                      "input_duration":10,
                      "K_bit":1,
                      "expected_flips":1,
                      "initial_silence":0,
                      "delta_t":2,
                      "seed": default_seed}
            
            task = KBitflipflop(**kwargs)
            task.visualize_task()
            input_dims, output_dims = task.get_input_output_dims()
            
            task_x = task.data[0]
            task_y = task.data[1]
            

            """Model Initialization"""
            #hidden_dim = 100000
            
            
            
            
            alpha = task.delta_t / 10
            device = "cuda"
            
            model = RNN(input_dims,K, hidden_dim, output_dims, alpha, default_seed, device)
            
            accuracy_list = []
            loss_list = []
            time_list = []
            
            
            "Model Training"
            
            epochs = 500
            #lr = 1e-1
            
            ee = tqdm(range(epochs))
            optimizer = optim.Adam(model.parameters(),lr=lr)
            loss_fn = nn.MSELoss()
            
            
            task_x_torch = (torch.from_numpy(task_x).float()).to(device)
            task_y_torch = (torch.from_numpy(task_y).float()).to(device)
            
            for epoch in ee:
                start_time = time.time()  # record start
                traj0 = torch.rand(task.num_trials , hidden_dim).to(device) # size: batch x hidden_dim
                k0 = ((traj0 @ model.n.T).T) / hidden_dim
                
                H,O = model.forward_latent(task_x_torch, k0, alpha)
               
                loss = loss_fn(O,task_y_torch)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                acc = torch.corrcoef(torch.stack((O.flatten(),task_y_torch.flatten())))[0,1].item()
            
                loss_list.append(loss.item())
                accuracy_list.append(acc)
                epoch_time = time.time() - start_time
                time_list.append(epoch_time)
            
                ee.set_postfix({"seed":default_seed,"N":hidden_dim, "lr":lr,"loss":loss.item(),
                                "acc": acc,"time":epoch_time})
                

            
            
            "Plotting Model Output and Groundtruth"
            plt.figure(figsize=(16,8))
            plt.plot(O[0,:,0].detach().cpu(),label="Model Output")
            plt.plot(task_y[0,:,0],label="Task Output")
            
            plt.legend()
            plt.savefig(f'result/seed_{default_seed}/hidden_dim_{hidden_dim}/lr_{lr}_figure.pdf')
            plt.close()
            
            np.savez(f'result/seed_{default_seed}/hidden_dim_{hidden_dim}/lr_{lr}_results.npz',loss_list=loss_list,accuracy_list=accuracy_list,time_list=time_list)
            torch.save(model.state_dict(),f'result/seed_{default_seed}/hidden_dim_{hidden_dim}/lr_{lr}_model.pt',)
            
            


