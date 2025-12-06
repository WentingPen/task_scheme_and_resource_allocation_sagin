import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data.sampler import BatchSampler, SubsetRandomSampler

class GlobalCritic(nn.Module):
    def __init__(self, params):
        super(GlobalCritic, self).__init__()
        self.params = params
        self.server_num = params.leo_num + params.haps_num

        def orthogonal_init(layer, gain = 1.0):
            for name, params in layer.named_parameters():
                if 'bias' in name:
                    nn.init.constant_(params, 0)
                elif 'weight' in name:
                    nn.init.orthogonal_(params, gain = gain)
        global_obs_dim = params.user_obs_dim * params.user_num + self.params.server_obs_dim * self.server_num
        critic_hid_dim = params.critic_hid_dim

        self.value_dim = 3 

        self.fc1 = nn.Linear(global_obs_dim, critic_hid_dim[0])
        self.fc2 = nn.Linear(critic_hid_dim[0], critic_hid_dim[1])
        self.fc3 = nn.Linear(critic_hid_dim[1], self.value_dim) # 输出状态价值[user_value, leo_value, haps_value]
        self.tanh = nn.Tanh()

        orthogonal_init(self.fc1)
        orthogonal_init(self.fc2)
        orthogonal_init(self.fc3)

    def forward(self, global_obs):
        x = torch.tanh(self.fc1(global_obs))
        x = torch.tanh(self.fc2(x))
        state_value = self.fc3(x)
        return state_value
    
    def optimize(self, params):
        """定义优化器"""
        self.optimizer = torch.optim.Adam(self.parameters(), lr=params.critic_lr)
    
    def train_global_critic(self, v_inputs, v_targets):
        """训练全局状态价值网络
        Args:
            v_inputs: 全局状态输入，shape: [train_freq * train_time_slot, global_obs_dim]
            v_targets: 目标价值（GAE计算得到的V-target），shape: [train_freq * train_time_slot, 1]
        
        Returns:
            avg_loss: 该轮训练的平均损失"""
        # v_total_size = self.params.train_freq * self.params.train_time_slot
        v_inputs = v_inputs.to(next(self.parameters()).device)
        v_targets = v_targets.to(next(self.parameters()).device)
        
        v_total_size = v_targets.size(0)
        total_loss = 0.0
        batch_count = 0
        for e in range(self.params.epochs):
            for v_idx in BatchSampler(SubsetRandomSampler(range(v_total_size)), self.params.batch_size, False):
                state_value = self.forward(v_inputs[v_idx])
                loss = F.mse_loss(v_targets[v_idx], state_value)
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), self.params.values_grad_norm)
                self.optimizer.step()
                total_loss += loss.item()
                batch_count += 1
        avg_loss = total_loss / batch_count if batch_count > 0 else 0.0
        return avg_loss
