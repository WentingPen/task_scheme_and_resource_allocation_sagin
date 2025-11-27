import torch
import torch.nn as nn
from network.leo_policy import LEOActorNetwork
from torch.distributions import Dirichlet

class LeoAgent:
    def __init__(self, agent_id, params, device):
        self.agent_id = agent_id
        self.params = params
        self.device = device
        self.env = None

        self.act_net = LEOActorNetwork(params).to(self.device)
    
    def choose_action(self, obs):
        """
        Returns:
            action: [bw_alloc (user_num), compute_alloc (user_num)]
            action_log_prob: log probability of the action
        """
        with torch.no_grad():        
            obs = torch.tensor(obs, dtype=torch.float32).to(self.device)
            bw_alpha, compute_alpha = self.act_net(obs) 
            
            bw_mask = torch.zeros_like(bw_alpha)    #alpha shape: [1, user_num]
            compute_mask = torch.zeros_like(compute_alpha)  #alpha shape: [1, user_num]

            for user_idx, user_agent in enumerate(self.env.available_users):
                user_id = user_agent.agent_id
                if user_agent in self.env.connected_users:
                    bw_mask[user_idx] = 1.0
                has_tasks = (user_id in self.env.task_to_process) and (len(self.env.task_to_process[user_id]) > 0)
                if has_tasks or (user_agent in self.env.connected_users):
                    compute_mask[user_idx] = 1.0
            
            masked_bw_alpha = bw_alpha * bw_mask + 1  # 避免为0
            masked_compute_alpha = compute_alpha * compute_mask + 1  # 避免为0

            bw_dist = Dirichlet(masked_bw_alpha)
            compute_dist = Dirichlet(masked_compute_alpha)

            # 2. 采样动作 (得到具体的分配比例，和为1)
            raw_bw_action = bw_dist.sample()
            raw_compute_action = compute_dist.sample()

            raw_bw_action = raw_bw_action / raw_bw_action.sum(dim=-1, keepdim=True)
            raw_compute_action = raw_compute_action / raw_compute_action.sum(dim=-1, keepdim=True)

            bw_action = raw_bw_action * bw_mask
            compute_action = raw_compute_action * compute_mask

            bw_action = bw_action / (bw_action.sum(dim=-1, keepdim=True) + 1e-6)  # 归一化，和为1
            compute_action = compute_action / (compute_action.sum(dim=-1, keepdim=True) + 1e-6)  # 归一化，和为1
            # 3. 计算对数概率
            bw_logprob = bw_dist.log_prob(raw_bw_action)
            compute_logprob = compute_dist.log_prob(raw_compute_action)

            action = torch.cat([bw_action, compute_action], dim=-1) # shape: [1, user_num*2]
            action_log_prob = bw_logprob + compute_logprob  #shape: [1]
            return action.cpu().numpy(), action_log_prob.cpu().numpy()

