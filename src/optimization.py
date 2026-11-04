import math
import torch
from torch.utils.data import WeightedRandomSampler
import torch.optim as optim

def get_bounded_sqrt_sampler(train_df, combo_col='combo'):
    combo_counts = train_df[combo_col].value_counts()
    n_clean = combo_counts.get("clean", 1)
    
    group_weights = {
        g: min(math.sqrt(n_clean / count), 5.0) 
        for g, count in combo_counts.items()
    }
    
    sample_weights = train_df[combo_col].map(group_weights).values
    
    sampler = WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(train_df),
        replacement=True
    )
    return sampler

def get_warmup_cosine_scheduler(optimizer, warmup_steps, total_steps):
    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step + 1) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.01, 0.5 * (1.0 + math.cos(math.pi * progress)))
        
    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)