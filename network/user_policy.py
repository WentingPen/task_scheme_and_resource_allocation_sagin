import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

class UserActorNetwork(nn.Module):
    def __init__(self, params):
        super(UserActorNetwork, self).__init__()
        self.params = params

        self.fc1 = nn.Linear(self.params.user_obs_dim, self.params.user_hid_dim[0])
        self.fc2 = nn.Linear(self.params.user_hid_dim[0], self.params.user_hid_dim[1])
        self.action_head = nn.Linear(self.params.user_hid_dim[1], self.params.leo_num + self.params.haps_num)  

    def forward(self, x):
        """
        前向传播
        Args:
            state: 环境观测状态 tensor
        Returns:
            dist: 动作概率分布 (Categorical)
        """
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        action_logits = self.action_head(x)
        # 返回分类分布，UserAgent 会调用 .sample() 或 .argmax()
        return Categorical(logits=action_logits)
    def optimize(self, params):
        """定义优化器"""
        self.optimizer = torch.optim.Adam(self.parameters(), lr=params.user_actor_lr)
    

    def train_user_actor(self, user_id, user_obss, user_acts, user_act_logprobs, advantages):
        """训练用户策略网络
        Args:
            agent_id: 当前训练的 user agent 的 ID (0 到 user_num-1)
            user_obss: 所有 user agents 的观测数据
            user_acts: 所有 user agents 的动作数据
            user_act_logprobs: 所有 user agents 的旧对数概率
            advantages: 优势函数值（所有agents共享同一个全局优势）"""
        device = next(self.parameters()).device
        user_number = int(user_id.split('_')[-1])

        agent_obs = user_obss[:, user_number, :].to(device)  # 提取当前用户的观测数据[total_size, user_obs_dim]
        agent_acts = user_acts[:, user_number, :].to(device)  # 提取当前用户的动作数据[total_size, user_act_dim]
        agent_act_logprobs = user_act_logprobs[:, user_number, :].to(device)  # 提取当前用户的旧对数概率[total_size, 1]
        user_total_size = self.params.train_freq * self.params.train_time_slot

        for e in range(self.params.epochs):
            for u_idx in torch.utils.data.BatchSampler(
                torch.utils.data.SubsetRandomSampler(range(user_total_size)),
                self.params.batch_size,
                False
            ):
                batch_user_obs = agent_obs[u_idx]  # shape: [batch_size, user_obs_dim]
                batch_user_acts = agent_acts[u_idx]  # shape: [batch_size, user_action_dim]
                batch_user_act_logprobs = agent_act_logprobs[u_idx]  # shape: [batch_size, 1]
                batch_advantages = advantages[u_idx]  # shape: [batch_size, 1]
 
                node_select_dists = self.forward(batch_user_obs)

                node_select_logprobs = node_select_dists.log_prob(batch_user_acts.squeeze(-1)).unsqueeze(1)  # shape: [batch_size, 1]

                ratios = torch.exp(node_select_logprobs - batch_user_act_logprobs)  # shape: [batch_size, 1]
                surr1 = ratios * batch_advantages
                surr2 = torch.clamp(ratios, 1.0 - self.params.clip_param, 1.0 + self.params.clip_param) * batch_advantages
                ppo_loss = -torch.min(surr1, surr2).mean()

                # 计算熵以鼓励探索
                node_entropy = node_select_dists.entropy().mean()
                total_entropy = node_entropy       

                loss = ppo_loss - self.params.entropy_coef * total_entropy
            
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), self.params.max_grad_norm)
                self.optimizer.step()