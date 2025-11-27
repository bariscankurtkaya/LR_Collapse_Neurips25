import torch
from torch.utils.data import Dataset


class DMT(Dataset):  # Two stimulus sequence categorization
    def __init__(self, 
                 num_of_samples_per_each_class=128,
                 k=1,
                 input_interval=0.05, 
                 delay_interval=0.1, 
                 second_delay_interval = 0,
                 reaction_interval=0.1, 
                 post_reaction_interval=0.05,
                 delta_t=5e-3):
        super().__init__()

        self.batch_size = num_of_samples_per_each_class

        self.k = k

        self.input_interval = input_interval
        self.delay_interval = delay_interval
        self.reaction_interval = reaction_interval
        self.second_delay_interval = second_delay_interval
        self.post_reaction_interval = post_reaction_interval

        self.delta_t = delta_t
        
        
        self.inputs, self.outs = self.create_dataset()
        
    def gen_batch(self, batch_size):
        return self.inputs[:batch_size].numpy(), self.outs[:batch_size].unsqueeze(-1).numpy()

    def create_dataset(self, batch_size=None):
        if batch_size == None:
            batch_size = self.batch_size
            
        input_duration = int(self.input_interval/self.delta_t) 
        delay_duration = int(self.delay_interval/self.delta_t)
        second_delay_duration = int(self.second_delay_interval/self.delta_t)
        reaction_duration = int(self.reaction_interval/self.delta_t)
        post_reaction_duration = int(self.post_reaction_interval/self.delta_t)
        
        t_len = input_duration*2 + delay_duration + second_delay_duration + reaction_duration + post_reaction_duration
        
        input_start_1 = 0
        input_end_1 = input_start_1 + input_duration
        
        input_start_2 = input_end_1 + delay_duration
        input_end_2 = input_start_2 + input_duration
        
        reaction_start = input_end_2 + second_delay_duration
        reaction_end = reaction_start + reaction_duration
        
        self.rs = reaction_start
        self.re = reaction_end
        
        if self.k == 1:
            possibilities = [-1, 1]
            accumulator = []
            for cue1 in range(len(possibilities)):
                for cue2 in range(len(possibilities)):
                    input1 = torch.zeros((t_len, self.k))
                    out1 = torch.zeros((t_len, self.k))
                    
                    input1[input_start_1:input_end_1, 0] = possibilities[cue1]
                    input1[input_start_2:input_end_2, 0] = possibilities[cue2]
                    
                    out1[reaction_start:reaction_end] = 1 if possibilities[cue1] == possibilities[cue2] else -1
                    
                    pair1 = torch.cat((input1.unsqueeze(0), out1.unsqueeze(0)), dim=0)
                    accumulator.append(pair1.unsqueeze(0))
            
            dataset = torch.cat(accumulator, dim=0)
            dataset = dataset.repeat(batch_size, 1, 1, 1)
            
            return dataset[:,0,:,:], dataset[:,1,:,0]
        elif self.k > 1:
            possibilities = list(range(self.k))
            accumulator_inp = []
            accumulator_out = []
            for cue1 in range(len(possibilities)):
                for cue2 in range(len(possibilities)):
                    input1 = torch.zeros((t_len, self.k))
                    out1 = torch.zeros((t_len, 1))
                    
                    input1[input_start_1:input_end_1, possibilities[cue1]] = 1
                    input1[input_start_2:input_end_2, possibilities[cue2]] = 1
                    
                    out1[reaction_start:reaction_end, 0] = 1 if possibilities[cue1] == possibilities[cue2] else -1
                    
                    pair1 = input1
                    accumulator_inp.append(pair1.unsqueeze(0))
                    accumulator_out.append(out1.unsqueeze(0))
                    
            inputs = torch.cat(accumulator_inp, dim=0)
            inputs = inputs.repeat(batch_size, 1, 1)
            outs = torch.cat(accumulator_out, dim=0)
            outs = outs.repeat(batch_size, 1, 1)
            
            return inputs[:,:,:], outs[:,:,0]
        
    
    def __str__(self):
        return f'DMT'
    
    def __len__(self):
        return self.dataset.shape[0]
    
    def __getitem__(self, index):
        return self.dataset[index][0], self.dataset[index][1]
    
    def get_reaction_start(self):
        return self.rs
        
    def get_reaction_end(self):
        return self.re
        