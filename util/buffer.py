import numpy as np
import copy
import torch

class RolloutBuffer:
    def __init__(self, params):
        self.params = params
        self.params = params
        self.user_num = params.user_num
        self.leo_num = params.leo_num
        self.haps_num = params.haps_num
        self.server_num = self.leo_num + self.haps_num

        self.user_obs_dim = params.user_obs_dim
        self.server_obs_dim = params.server_obs_dim

        self.train_time_slot = params.train_time_slot

        self.user_action_dim = params.user_action_dim
        self.server_action_dim = params.server_action_dim

        self.global_obs_dim = (self.user_obs_dim * self.user_num + 
                               self.server_obs_dim * self.server_num)
        self.gamma = params.gamma   # 折扣因子
        self.lamda = params.lamda   # GAE 参数
        self.train_freq = params.train_freq     # 每隔多少时间步进行一次训练

        self.ps = [0, 0]    # 用户和服务器的指针位置
        self.user_obs = [[None for _ in range(self.train_time_slot + 1)] 
                         for _ in range(self.train_freq)]
        self.server_obs = [[None for _ in range(self.train_time_slot + 1)] 
                         for _ in range(self.train_freq)]
        
        self.user_actions = [[None for _ in range(self.train_time_slot + 1)] 
                             for _ in range(self.train_freq)]
        self.server_actions = [[None for _ in range(self.train_time_slot + 1)] 
                               for _ in range(self.train_freq)]
        
        self.user_logprobs = [[None for _ in range(self.train_time_slot + 1)]
                             for _ in range(self.train_freq)]
        self.server_logprobs = [[None for _ in range(self.train_time_slot + 1)]
                               for _ in range(self.train_freq)]
        # 修改：奖励存储维度改为 [freq, slot, 1]
        self.user_rewards = np.zeros((self.train_freq, self.train_time_slot, 1), dtype=np.float32)
        self.leo_rewards = np.zeros((self.train_freq, self.train_time_slot, 1), dtype=np.float32)
        self.haps_rewards = np.zeros((self.train_freq, self.train_time_slot, 1), dtype=np.float32)

        self.maskes = [[None for _ in range(self.train_time_slot + 1)]
                         for _ in range(self.train_freq)]
          
    def store(self, user_obs, server_obs, user_actions, server_actions, user_rewards, leo_rewards, haps_rewards, user_logprobs, server_logprobs):
        """存储单个时间步的数据"""
        self.user_obs[self.ps[0]][self.ps[1]] = copy.copy(user_obs)#dim: [user_num, user_obs_dim]
        self.server_obs[self.ps[0]][self.ps[1]] = copy.copy(server_obs)   #dim: [server_num, server_obs_dim]
        
        self.user_actions[self.ps[0]][self.ps[1]] = copy.copy(user_actions) #dim: [user_num, user_action_dim]
        self.server_actions[self.ps[0]][self.ps[1]] = copy.copy(server_actions) #dim: [server_num, server_action_dim]
        
        # 修改：存储标量奖励
        self.user_rewards[self.ps[0]][self.ps[1]] = user_rewards   
        self.leo_rewards[self.ps[0]][self.ps[1]] = leo_rewards   
        self.haps_rewards[self.ps[0]][self.ps[1]] = haps_rewards

        # self.maskes[self.ps[0]][self.ps[1]] = 1 - float(done)

        self.user_logprobs[self.ps[0]][self.ps[1]] = copy.copy(user_logprobs)   #dim: [user_num, 1]
        self.server_logprobs[self.ps[0]][self.ps[1]] = copy.copy(server_logprobs)  #dim: [server_num, 1]

        self.ps[1] += 1
        if self.ps[1] >= self.train_time_slot:
            self.ps[1] = 0
            self.ps[0] = (self.ps[0] + 1) % self.train_freq
        
    def finish_episode(self):
        """结束一次episode，重置指针"""
        self.ps[0] += 1
        self.ps[1] = 0
    
    def get_train_data(self, value_net):
        device = next(value_net.parameters()).device
        # --- 1. 准备全局状态输入 ---
        v_inputs = torch.zeros([self.train_freq, self.train_time_slot + 1, self.global_obs_dim])
        
        user_reward_array = np.zeros((self.train_freq, self.train_time_slot, 1), dtype=np.float32)
        leo_reward_array = np.zeros((self.train_freq, self.train_time_slot, 1), dtype=np.float32)
        haps_reward_array = np.zeros((self.train_freq, self.train_time_slot, 1), dtype=np.float32)

        # mask_array = np.zeros((self.train_freq, self.train_time_slot), dtype=np.float32)
        for i in range(self.train_freq):
            for j in range(self.train_time_slot):
                # mask_array[i, j] = self.maskes[i][j]
                user_reward_array[i, j] = self.user_rewards[i][j]
                leo_reward_array[i, j] = self.leo_rewards[i][j]
                haps_reward_array[i, j] = self.haps_rewards[i][j]
        # masks = torch.tensor(mask_array, dtype=torch.float, device=device).unsqueeze(-1)
        
        for i in range(self.train_freq):
            for j in range(self.train_time_slot + 1):
                user_obs = copy.copy(self.user_obs[i][j])
                server_obs = copy.copy(self.server_obs[i][j])

                if user_obs is None and j <= self.train_time_slot:
                    user_obs = [np.zeros(self.user_obs_dim, dtype=np.float32) for _ in range(self.user_num)]
                if server_obs is None and j <= self.train_time_slot:
                    server_obs = [np.zeros(self.server_obs_dim, dtype=np.float32) for _ in range(self.server_num)]   

                # 拼接
                user_obs_concat = np.concatenate(user_obs)#dim : [user_num * user_obs_dim]
                server_obs_concat = np.concatenate(server_obs)#dim : [server_num * server_obs_dim]
                v_input = np.concatenate([user_obs_concat, server_obs_concat]) #dim : [global_obs_dim]
                v_inputs[i][j] = torch.from_numpy(v_input).float()

        with torch.no_grad():
            v_inputs = torch.as_tensor(v_inputs, dtype=torch.float32, device=device) 
            vs = value_net(v_inputs.reshape(-1, self.global_obs_dim))   #[train_freq * (train_time_slot + 1), 3]
            vs = vs.reshape(self.train_freq, self.train_time_slot + 1, 3)
        
        user_rewards = torch.tensor(user_reward_array, dtype=torch.float, device=device) # [freq, slot, 1]
        leo_rewards = torch.tensor(leo_reward_array, dtype=torch.float, device=device)   # [freq, slot, 1]
        haps_rewards = torch.tensor(haps_reward_array, dtype=torch.float, device=device) # [freq, slot, 1]
        
        # 拼接奖励 [freq, slot, 3]
        rewards = torch.cat([user_rewards, leo_rewards, haps_rewards], dim=-1)  
        
        # 计算 TD error (deltas) [freq, slot, 3]
        vs_detached = vs.detach()
        deltas = rewards + self.gamma * vs_detached[:, 1: self.train_time_slot + 1, :] - vs_detached[:, 0: self.train_time_slot, :]
        
        gae = torch.zeros(3, device=device)
        advs = torch.zeros([self.train_freq, self.train_time_slot, 3], device=device)

        for t in reversed(range(self.train_time_slot)):
            gae = deltas[:, t] + self.gamma * self.lamda * gae
            advs[:, t] = gae
        
        v_targets = advs + vs_detached[:, 0: self.train_time_slot]
        advs = advs.reshape(-1, 3)
        advs = (advs - advs.mean(dim=(0,1), keepdim=True)) / (advs.std(dim=(0,1), keepdim=True) + 1e-5)
        advs = torch.clamp(advs, -10.0, 10.0)

        # 准备 Critic 训练数据
        v_inputs = v_inputs[:,0:self.train_time_slot].reshape(-1, self.global_obs_dim)
        v_targets = v_targets.reshape([-1, 3]) # [batch, 3]
        v_targets = torch.as_tensor(v_targets, dtype=torch.float32, device=device)
        
        # advs shape: [freq, slot, 3] -> reshape -> [batch, 3]
        user_advs = advs[:, 0] 
        leo_advs = advs[:, 1]
        haps_advs = advs[:, 2]
        

        #train data -> policy network
        user_p_inputs = torch.zeros([self.train_freq, self.train_time_slot, self.user_num, self.user_obs_dim])
        server_p_inputs = torch.zeros([self.train_freq, self.train_time_slot, self.server_num, self.server_obs_dim])

        user_actions = torch.zeros([self.train_freq, self.train_time_slot, self.user_num, self.user_action_dim])
        server_actions = torch.zeros([self.train_freq, self.train_time_slot, self.server_num, self.server_action_dim])
        
        user_act_logprobs = torch.zeros([self.train_freq, self.train_time_slot, self.user_num, 1])
        server_act_logprobs = torch.zeros([self.train_freq, self.train_time_slot, self.server_num, 1])

        for i in range(self.train_freq):
            for j in range(self.train_time_slot):
                for k in range(self.user_num):
                    user_p_inputs[i][j][k] = torch.tensor(self.user_obs[i][j][k], dtype=torch.float)
                    user_actions[i][j][k] = torch.tensor(self.user_actions[i][j][k]).reshape(-1)
                    log_prob = self.user_logprobs[i][j][k]
                    if isinstance(log_prob, torch.Tensor):
                        user_act_logprobs[i][j][k] = log_prob.detach().clone()
                    else:
                        user_act_logprobs[i][j][k] = torch.tensor(log_prob)

                for idx in range(self.server_num):    
                    server_p_inputs[i][j][idx] = torch.tensor(self.server_obs[i][j][idx], dtype=torch.float)
                    server_actions[i][j][idx] = torch.tensor(self.server_actions[i][j][idx]).reshape(-1)
                    log_prob = self.server_logprobs[i][j][idx]
                    if isinstance(log_prob, torch.Tensor):
                        server_act_logprobs[i][j][idx] = log_prob.detach().clone()
                    else:
                        server_act_logprobs[i][j][idx] = torch.tensor(log_prob)
        
        user_p_inputs = user_p_inputs.reshape([-1, self.user_num, self.user_obs_dim])
        server_p_inputs = server_p_inputs.reshape([-1, self.server_num, self.server_obs_dim])

        user_actions = user_actions.reshape([-1, self.user_num, self.user_action_dim])
        server_actions = server_actions.reshape([-1, self.server_num, self.server_action_dim])

        user_act_logprobs = user_act_logprobs.reshape([-1, self.user_num, 1])
        server_act_logprobs = server_act_logprobs.reshape([-1, self.server_num, 1])

        return v_inputs, v_targets, user_advs, leo_advs, haps_advs, user_p_inputs, user_actions, user_act_logprobs, server_p_inputs, server_actions, server_act_logprobs
    
    def clear(self):
        """重置缓冲区内容与指针"""
        self.ps = [0, 0]
        self.user_obs = [[None for _ in range(self.train_time_slot + 1)]
                         for _ in range(self.train_freq)]
        self.server_obs = [[None for _ in range(self.train_time_slot + 1)]
                           for _ in range(self.train_freq)]
        
        self.user_actions = [[None for _ in range(self.train_time_slot + 1)]
                             for _ in range(self.train_freq)]
        self.server_actions = [[None for _ in range(self.train_time_slot + 1)]
                               for _ in range(self.train_freq)]
        
        self.user_rewards = np.zeros((self.train_freq, self.train_time_slot, 1), dtype=np.float32)
        self.leo_rewards = np.zeros((self.train_freq, self.train_time_slot, 1), dtype=np.float32)
        self.haps_rewards = np.zeros((self.train_freq, self.train_time_slot, 1), dtype=np.float32)

        self.user_logprobs = [[None for _ in range(self.train_time_slot + 1)]
                              for _ in range(self.train_freq)]
        self.server_logprobs = [[None for _ in range(self.train_time_slot + 1)]
                                for _ in range(self.train_freq)]
        self.maskes = [[None for _ in range(self.train_time_slot + 1)]
                         for _ in range(self.train_freq)]