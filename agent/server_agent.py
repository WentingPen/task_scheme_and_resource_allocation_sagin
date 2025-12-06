import torch
import torch.nn as nn
from network.server_policy import ServerActorNetwork
from torch.distributions import Bernoulli

class ServerAgent:
    def __init__(self, agent_id, params, device):
        self.agent_id = agent_id
        self.params = params
        self.device = device
        self.env = None

        self.act_net = ServerActorNetwork(params).to(self.device)
    
    def choose_action(self, obs):
        """
        Returns:
            action: [bw_alloc (user_num), compute_alloc (user_num), target_node (user_num)]
            action_log_prob: log probability of the action
        """
        with torch.no_grad():
            obs = torch.tensor(obs, dtype=torch.float32).to(self.device)
            if obs.dim() == 1:
                obs = obs.unsqueeze(0) # shape: [1, obs_dim] 
            bw_dist, compute_dist, offload_prob, target_node_dist, bw_mask, compute_mask = self.act_net(obs) 

            if self.params.req_determininstic:
                raw_bw_action = bw_dist.mean
                raw_compute_action = compute_dist.mean
            else:
                raw_bw_action = bw_dist.sample()
                raw_compute_action = compute_dist.sample()
            
            raw_bw_action = torch.relu(raw_bw_action) * bw_mask
            raw_compute_action = torch.relu(raw_compute_action) * compute_mask

            bw_action = (raw_bw_action / bw_mask.sum(dim=1, keepdim=True)) * bw_mask
            compute_action = (raw_compute_action / compute_mask.sum(dim=1, keepdim=True)) * compute_mask

            bw_logprob = (bw_dist.log_prob(raw_bw_action) * bw_mask).sum()
            compute_logprob = (compute_dist.log_prob(raw_compute_action) * compute_mask).sum()

        
            offload_dist = Bernoulli(offload_prob)#bernoulli分布的值只有0和1
            is_offload = offload_dist.sample()  # shape: [1, user_num]
            if self.params.req_determininstic:
                raw_target_node = torch.argmax(target_node_dist.probs, dim=-1)  # shape: [1, user_num]
            else:
                raw_target_node = target_node_dist.sample()  # shape: [1, user_num]
            target_node = is_offload * raw_target_node + (-1.0) * (1 - is_offload) # 未卸载则目标节点为-1
              
            offload_logprob = offload_dist.log_prob(is_offload).sum()
            target_node_logprob = target_node_dist.log_prob(raw_target_node)  # shape: [1, user_num]
            total_offload_logprob = (offload_logprob + target_node_logprob * is_offload).sum()

            action = torch.cat([bw_action, compute_action, target_node], dim=-1) # shape: [1, user_num*3]
            action_log_prob = bw_logprob + compute_logprob + total_offload_logprob  #shape: [1]
            
            return action.cpu().numpy(), action_log_prob.cpu().numpy()

