import torch
from torch.utils.data import Dataset
import math

class DCDT(Dataset):
    def __init__(self, 
                 num_of_samples_per_each_class=128,
                 k=1,
                 input_interval=0.05, 
                 delay_interval=0.1, 
                 reaction_interval=0.1, 
                 post_reaction_interval=0.05,
                 delta_t=5e-3):
        super().__init__()

        self.batch_size = num_of_samples_per_each_class
        
        self.k = k

        self.input_interval = input_interval
        self.delay_interval = delay_interval
        self.reaction_interval = reaction_interval
        self.post_reaction_interval = post_reaction_interval

        self.delta_t = delta_t
        
        self.inputs, self.outs = self.create_dataset()
    
    def gen_batch(self, batch_size):
        return self.inputs[:batch_size].numpy(), self.outs[:batch_size].numpy()

    def create_dataset(self, batch_size=None):
        if batch_size == None:
            batch_size = self.batch_size
            
        input_duration = int(self.input_interval/self.delta_t) 
        delay_duration = int(self.delay_interval/self.delta_t)
        reaction_duration = int(self.reaction_interval/self.delta_t)
        post_reaction_duration = int(self.post_reaction_interval/self.delta_t)
        
        t_len = input_duration + delay_duration + reaction_duration + post_reaction_duration
        
        input_start = 0
        input_end = input_start + input_duration
        
        reaction_start = input_end + delay_duration
        reaction_end = reaction_start + reaction_duration
        
        if self.k == 1:
            input1 = torch.zeros((t_len, self.k))
            out1 = torch.zeros((t_len, self.k))
            
            input1[input_start:input_end, 0] = 1
            out1[reaction_start:reaction_end, 0] = 1
            
            input2 = torch.zeros((t_len, self.k))
            out2 = torch.zeros((t_len, self.k))
            
            input2[input_start:input_end, 0] = -1
            out2[reaction_start:reaction_end, 0] = -1
        
            pair1 = torch.cat((input1.unsqueeze(0), out1.unsqueeze(0)), dim=0)
            pair2 = torch.cat((input2.unsqueeze(0), out2.unsqueeze(0)), dim=0)
                
            dataset = torch.cat((pair1.unsqueeze(0), pair2.unsqueeze(0)), dim=0)
            
            dataset = dataset.repeat(batch_size, 1, 1, 1)
            return dataset[:, 0, :, :], dataset[:, 1, :, :]
            
        elif self.k > 1:
            
            accumulator = []
            for var in range(self.k):
                input1 = torch.zeros((t_len, self.k))
                out1 = torch.zeros((t_len, self.k))
                
                input1[input_start:input_end, var] = 1
                out1[reaction_start:reaction_end, var] = 1
                
            
                pair1 = torch.cat((input1.unsqueeze(0), out1.unsqueeze(0)), dim=0)
                accumulator.append(pair1.unsqueeze(0))
                
            dataset = torch.cat(accumulator, dim=0)
            
            dataset = dataset.repeat(batch_size, 1, 1, 1)
            return dataset[:, 0, :, :], dataset[:, 1, :, :]
    
    def __str__(self):
        return f'DCDT'
    
    def __len__(self):
        return self.inputs.shape[0]
    
    def __getitem__(self, index):
        return self.inputs[index][0], self.outputs[index][1]