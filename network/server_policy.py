import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Dirichlet, Bernoulli, Normal
from torch.utils.data.sampler import BatchSampler, SubsetRandomSampler

class ServerActorNetwork(nn.Module):#TODO: 资源分配用高斯分布再归一化
    def __init__(self, params):
        super(ServerActorNetwork, self).__init__()
        self.params = params
        self.num_servers = params.leo_num + params.haps_num

        self.fc1 = nn.Linear(self.params.server_obs_dim, self.params.leo_hid_dim[0])
        self.fc2 = nn.Linear(self.params.leo_hid_dim[0], self.params.leo_hid_dim[1])
        
        self.bw_mu_head = nn.Linear(self.params.leo_hid_dim[1], self.params.user_num)
        self.bw_sigma_head = nn.Linear(self.params.leo_hid_dim[1], self.params.user_num)

        self.compute_mu_head = nn.Linear(self.params.leo_hid_dim[1], self.params.user_num)
        self.compute_sigma_head = nn.Linear(self.params.leo_hid_dim[1], self.params.user_num)


        self.offload_head = nn.Linear(self.params.leo_hid_dim[1], self.params.user_num)
        self.target_node_head = nn.Linear(self.params.leo_hid_dim[1], self.params.user_num * self.num_servers)

    def _extract_masks_from_obs(self, obs):
        """ ### 修改：适配基于距离的观测结构 """
        # Obs结构: [Self_Pos(3), User_Dist(N), User_Task(3*N), Server_Info...]
        batch_size = obs.size(0)
        bw_mask = torch.zeros(batch_size, self.params.user_num, device=obs.device)
        compute_mask = torch.zeros(batch_size, self.params.user_num, device=obs.device)

        # 1. 提取用户距离信息 [batch_size, user_num]
        dist_start = 3
        dist_end = 3 + self.params.user_num
        user_dists = obs[:, dist_start:dist_end] 
        
        # 2. 提取用户任务信息 [batch_size, user_num, 3]
        task_info_start = dist_end
        task_info_end = task_info_start + self.params.user_num * 3
        all_user_task = obs[:, task_info_start:task_info_end].reshape(
            batch_size, self.params.user_num, 3)

        # 判断连接状态: 距离 < 0.99 (归一化距离，1.0代表未连接)
        is_connected = (user_dists < 0.99)
        
        # 判断是否有任务: task_num > 0
        has_tasks = (all_user_task[:, :, 0] > 1e-6)

        # 设置mask
        bw_mask[is_connected] = 1.0
        compute_mask[is_connected | has_tasks] = 1.0

        return bw_mask, compute_mask

    def forward(self, obs):
        """
        前向传播
        Args:
            state: 环境观测状态 tensor
        Returns:
            bw_dist: 带宽分配的动作概率分布 (Categorical)
            compute_dist: 计算资源分配的动作概率分布 (Categorical)
        """
        bw_mask, compute_mask = self._extract_masks_from_obs(obs=obs)
        
        x = F.relu(self.fc1(obs))
        x = F.relu(self.fc2(x))
        
        bw_mu = torch.sigmoid(self.bw_mu_head(x))  # shape: [batch_size, user_num]
        bw_sigma = F.softplus(self.bw_sigma_head(x)) + 1e-3  # shape: [batch_size, user_num]

        compute_mu = torch.sigmoid(self.compute_mu_head(x))  # shape: [batch_size, user_num]
        compute_sigma = F.softplus(self.compute_sigma_head(x)) + 1e-3

        masked_bw_mu = bw_mu * bw_mask
        masked_compute_mu = compute_mu * compute_mask

        bw_dist = Normal(masked_bw_mu, bw_sigma)
        compute_dist = Normal(masked_compute_mu, compute_sigma)

        offload_prob = torch.sigmoid(self.offload_head(x))  # shape: [batch_size, user_num]
        target_node_logits = self.target_node_head(x).view(-1, self.params.user_num, self.num_servers)  # shape: [batch_size, user_num, num_servers]
        target_node_dist = Categorical(logits=target_node_logits)   #返回概率分布

        return bw_dist, compute_dist, offload_prob, target_node_dist, bw_mask, compute_mask


    def optimize(self, params):
        """定义优化器"""
        self.optimizer = torch.optim.Adam(self.parameters(), lr=params.server_actor_lr)
    
    def train_server_actor(self, server_id, server_obss, server_acts, server_act_logprobs, advantages, entropy_coef):
        """训练服务器策略网络
        Args:
            server_id: 当前训练的服务器 agent 的 ID (0 到 server_num-1)
            server_obss: 所有服务器 agents 的观测数据
            server_acts: 所有服务器 agents 的动作数据
            server_act_logprobs: 所有服务器 agents 的旧对数概率
            advantages: 优势函数值（所有agents共享同一个全局优势）"""
        
        device = next(self.parameters()).device
        if server_id.startswith("leo"):
            server_number = int(server_id.split('_')[-1])
        else:
            server_number = self.params.leo_num + int(server_id.split('_')[-1])

        agent_obs = server_obss[:, server_number, :].to(device)  # 提取当前服务器的观测数据[total_size, server_obs_dim]
        agent_acts = server_acts[:, server_number, :].to(device)  # 提取当前服务器的动作数据[total_size, server_act_dim]
        agent_act_logprobs = server_act_logprobs[:, server_number, :].to(device)  # 提取当前服务器的旧对数概率[total_size, 1]
        
        server_total_size = self.params.train_freq * self.params.train_time_slot
        
        for e in range(self.params.epochs):
            for s_idx in BatchSampler(
                SubsetRandomSampler(range(server_total_size)),
                self.params.batch_size,
                False
            ):
                batch_server_obs = agent_obs[s_idx]  # shape: [batch_size, server_obs_dim]
                batch_server_acts = agent_acts[s_idx]  # shape: [batch_size, server_act_dim]
                batch_server_old_logprobs = agent_act_logprobs[s_idx]  # shape: [batch_size, 1]
                batch_advantages = advantages[s_idx]  # shape: [batch_size, 1]

                user_num = self.params.user_num
                batch_bw = batch_server_acts[:, :user_num]
                batch_compute = batch_server_acts[:, user_num:2*user_num]
                batch_target_nodes = batch_server_acts[:, 2*user_num:]  # shape: [batch_size, user_num]
                
                bw_dist, compute_dist, offload_prob, target_node_dist, bw_mask, compute_mask = self.forward(batch_server_obs)
                
                offload_dist = Bernoulli(probs=offload_prob)

                bw_logprob =(bw_dist.log_prob(batch_bw) * bw_mask).sum(dim=1, keepdim=True)
                compute_logprob = (compute_dist.log_prob(batch_compute) * compute_mask).sum(dim=1, keepdim=True)

                is_offload = (batch_target_nodes >= 0).float()  # shape: [batch_size, user_num]
                
                offload_logprob = offload_dist.log_prob(is_offload).sum(dim=1, keepdim=True)  # shape: [batch_size, 1]

                safe_target_nodes = batch_target_nodes.long().clamp(min=0)
                target_node_logprob = target_node_dist.log_prob(safe_target_nodes)  

                # 只有决定卸载的任务才计算目标选择的概率
                masked_target_node_logprob = (target_node_logprob * is_offload).sum(dim=1, keepdim=True) # [batch, 1]
                
                total_offload_logprob = offload_logprob + masked_target_node_logprob
                
                new_logprob = bw_logprob + compute_logprob + total_offload_logprob
                
                # PPO 损失计算
                ratio = torch.exp(new_logprob - batch_server_old_logprobs)  # shape: [batch_size, 1]
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1.0 - self.params.clip_param, 
                                    1.0 + self.params.clip_param) * batch_advantages
                ppo_loss = -torch.min(surr1, surr2).mean()

                #entropy loss鼓励探索
                bw_entropy = (bw_dist.entropy() * bw_mask).mean()
                compute_entropy = (compute_dist.entropy() * compute_mask).mean()

                offload_entropy = offload_dist.entropy().mean()
                target_node_entropy = (target_node_dist.entropy() * is_offload).mean()
                entropy = bw_entropy + compute_entropy + offload_entropy + target_node_entropy
                loss = ppo_loss - entropy_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), self.params.max_grad_norm)
                self.optimizer.step()
