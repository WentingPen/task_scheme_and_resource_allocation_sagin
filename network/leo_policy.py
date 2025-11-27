import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Dirichlet
from torch.utils.data.sampler import BatchSampler, SubsetRandomSampler

class LEOActorNetwork(nn.Module):#TODO: 资源分配用高斯分布再归一化
    def __init__(self, params):
        super(LEOActorNetwork, self).__init__()
        self.params = params

        self.fc1 = nn.Linear(self.params.leo_obs_dim, self.params.leo_hid_dim[0])
        self.fc2 = nn.Linear(self.params.leo_hid_dim[0], self.params.leo_hid_dim[1])
        
        self.bw_head = nn.Linear(self.params.leo_hid_dim[1], self.params.user_num)
        self.compute_head = nn.Linear(self.params.leo_hid_dim[1], self.params.user_num)

    def forward(self, x):
        """
        前向传播
        Args:
            state: 环境观测状态 tensor
        Returns:
            bw_dist: 带宽分配的动作概率分布 (Categorical)
            compute_dist: 计算资源分配的动作概率分布 (Categorical)
        """
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        
        bw_alpha = F.softplus(self.bw_head(x)) + 1.0
        compute_alpha = F.softplus(self.compute_head(x)) + 1.0
        # 返回 Dirichlet 分布，LeoAgent 会调用 .sample() 或 .argmax()
        return bw_alpha, compute_alpha
    

    def optimize(self, params):
        """定义优化器"""
        self.optimizer = torch.optim.Adam(self.parameters(), lr=params.leo_actor_lr)
    
    def train_leo_actor(self, leo_id, leo_obss, leo_acts, leo_act_logprobs, advantages):
        """训练服务器策略网络
        Args:
            leo_id: 当前训练的 leo agent 的 ID (0 到 leo_num-1)
            leo_obss: 所有 leo agents 的观测数据
            leo_acts: 所有 leo agents 的动作数据
            leo_act_logprobs: 所有 leo agents 的旧对数概率
            advantages: 优势函数值（所有agents共享同一个全局优势）"""
        device = next(self.parameters()).device
        leo_number = int(leo_id.split('_')[-1])

        agent_obs = leo_obss[:, leo_number, :].to(device)  # 提取当前服务器的观测数据[total_size, leo_obs_dim]
        agent_acts = leo_acts[:, leo_number, :].to(device)  # 提取当前服务器的动作数据[total_size, leo_act_dim]
        agent_act_logprobs = leo_act_logprobs[:, leo_number, :].to(device)  # 提取当前服务器的旧对数概率[total_size, 1]
        leo_total_size = self.params.train_freq * self.params.train_time_slot

        for e in range(self.params.epochs):
            for s_idx in BatchSampler(
                SubsetRandomSampler(range(leo_total_size)),
                self.params.batch_size,
                False
            ):
                batch_leo_obs = agent_obs[s_idx]  # shape: [batch_size, leo_obs_dim]
                batch_leo_acts = agent_acts[s_idx]  # shape: [batch_size, leo_act_dim]
                batch_leo_old_logprobs = agent_act_logprobs[s_idx]  # shape: [batch_size, 1]
                batch_advantages = advantages[s_idx]  # shape: [batch_size, 1]

                user_num = self.params.user_num
                batch_bw = batch_leo_acts[:, :user_num]
                batch_compute = batch_leo_acts[:, user_num:2*user_num]
               
                bw_alpha, compute_alpha = self.forward(batch_leo_obs)
                batch_size = batch_leo_obs.size(0)

                bw_mask = torch.zeros(batch_size, self.params.user_num).to(device)
                compute_mask = torch.zeros(batch_size, self.params.user_num).to(device)

                # 向量化生成掩码
                # 提取所有用户位置部分 [batch_size, user_num, 3]
                user_pos_start = 3
                user_pos_end = 3 + self.params.user_num * 3
                all_user_pos = batch_leo_obs[:, user_pos_start:user_pos_end].reshape(
                    batch_size, self.params.user_num, 3)
                
                # 提取所有用户任务部分 [batch_size, user_num, 3] (task_num, data, compute)
                task_info_start = user_pos_end
                all_user_task = batch_leo_obs[:, task_info_start:].reshape(
                    batch_size, self.params.user_num, 3)

                # 判断连接状态: 位置不全为0
                is_connected = (all_user_pos.abs().sum(dim=2) > 1e-6) # [batch_size, user_num]
                
                # 判断是否有任务: task_num > 0
                has_tasks = (all_user_task[:, :, 0] > 0.5) # [batch_size, user_num]

                bw_mask[is_connected] = 1.0
                # compute mask: connected OR has tasks
                compute_mask[is_connected | has_tasks] = 1.0

                # 应用掩码并构建分布
                masked_bw_alpha = bw_alpha * bw_mask + 1
                masked_compute_alpha = compute_alpha * compute_mask + 1

                bw_dist = Dirichlet(masked_bw_alpha)
                compute_dist = Dirichlet(masked_compute_alpha)

                safe_bw_acts = torch.clamp(batch_bw, min=1e-3, max=1.0)
                safe_bw_acts = safe_bw_acts / safe_bw_acts.sum(dim=1, keepdim=True)
                
                safe_compute_acts = torch.clamp(batch_compute, min=1e-3, max=1.0)
                safe_compute_acts = safe_compute_acts / safe_compute_acts.sum(dim=1, keepdim=True)

                new_bw_logprob = bw_dist.log_prob(safe_bw_acts).unsqueeze(1)
                new_compute_logprob = compute_dist.log_prob(safe_compute_acts).unsqueeze(1)
                
                new_logprob = new_bw_logprob + new_compute_logprob

                # PPO 损失计算
                ratio = torch.exp(new_logprob - batch_leo_old_logprobs)  # shape: [batch_size, 1]
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1.0 - self.params.clip_param, 
                                    1.0 + self.params.clip_param) * batch_advantages
                ppo_loss = -torch.min(surr1, surr2).mean()

                #entropy loss鼓励探索
                entropy = bw_dist.entropy().mean() + compute_dist.entropy().mean()

                loss = ppo_loss - self.params.entropy_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), self.params.max_grad_norm)
                self.optimizer.step()
    