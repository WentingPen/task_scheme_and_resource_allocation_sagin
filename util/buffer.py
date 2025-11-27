import numpy as np
import copy
import torch

class RolloutBuffer:
    def __init__(self, params):
        self.params = params
        self.params = params
        self.user_num = params.user_num
        self.leo_num = params.leo_num
        self.user_obs_dim = params.user_obs_dim
        self.leo_obs_dim = params.leo_obs_dim
        self.train_time_slot = params.train_time_slot
        self.user_action_dim = params.user_action_dim
        self.leo_action_dim = params.leo_action_dim
        self.global_obs_dim = self.user_obs_dim * self.user_num + self.leo_obs_dim * self.leo_num
        self.gamma = params.gamma   # 折扣因子
        self.lamda = params.lamda   # GAE 参数
        self.train_freq = params.train_freq     # 每隔多少时间步进行一次训练

        self.ps = [0, 0]    # 用户和服务器的指针位置
        self.user_obs = [[None for _ in range(self.train_time_slot + 1)] 
                         for _ in range(self.train_freq)]
        self.leo_obs = [[None for _ in range(self.train_time_slot + 1)] 
                           for _ in range(self.train_freq)]
        self.user_actions = [[None for _ in range(self.train_time_slot + 1)] 
                             for _ in range(self.train_freq)]
        self.leo_actions = [[None for _ in range(self.train_time_slot + 1)] 
                               for _ in range(self.train_freq)]
        self.joint_rewards = [[None for _ in range(self.train_time_slot + 1)]
                              for _ in range(self.train_freq)]
        self.user_logprobs = [[None for _ in range(self.train_time_slot + 1)]
                             for _ in range(self.train_freq)]
        self.leo_logprobs = [[None for _ in range(self.train_time_slot + 1)]
                             for _ in range(self.train_freq)]
        
    def store(self, user_obs, leo_obs, user_actions, leo_actions, joint_rewards, user_logprobs, leo_logprobs):
        """存储单个时间步的数据"""
        self.user_obs[self.ps[0]][self.ps[1]] = copy.copy(user_obs)#dim: [user_num, user_obs_dim]
        self.leo_obs[self.ps[0]][self.ps[1]] = copy.copy(leo_obs)   #dim: [leo_num, leo_obs_dim]
        self.user_actions[self.ps[0]][self.ps[1]] = copy.copy(user_actions) #dim: [user_num, user_action_dim]
        self.leo_actions[self.ps[0]][self.ps[1]] = copy.copy(leo_actions) #dim: [leo_num, leo_action_dim]
        self.joint_rewards[self.ps[0]][self.ps[1]] = copy.copy(joint_rewards)   #dim: scalar
        self.user_logprobs[self.ps[0]][self.ps[1]] = copy.copy(user_logprobs)   #dim: [user_num, 1]
        self.leo_logprobs[self.ps[0]][self.ps[1]] = copy.copy(leo_logprobs)  #dim: [leo_num, 1]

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
        # --- 1. 准备全局状态输入，用于计算V值 ---
        v_inputs = torch.zeros([self.train_freq, self.train_time_slot + 1, self.global_obs_dim])
        reward_array = np.zeros((self.train_freq, self.train_time_slot), dtype=np.float32)
        #
        for i in range(self.train_freq):
            for j in range(self.train_time_slot):
                reward = self.joint_rewards[i][j]
                if reward is None:
                    print(f"Error: reward is None at train_freq {i}, time_slot {j}")
                    reward = 0.0
                reward_array[i, j] = float(reward)
        #
        for i in range(self.train_freq):
            for j in range(self.train_time_slot + 1):
                user_obs = copy.copy(self.user_obs[i][j])
                leo_obs = copy.copy(self.leo_obs[i][j])
                if user_obs is None:
                    if j <= self.train_time_slot:
                        print(f"Error: user_obs is None at train_freq {i}, time_slot {j}")
                        user_obs = [np.zeros(self.user_obs_dim, dtype=np.float32) for _ in range(self.user_num)]
                if leo_obs is None:
                    if j <= self.train_time_slot:
                        print(f"Error: leo_obs is None at train_freq {i}, time_slot {j}")
                        leo_obs = [np.zeros(self.leo_obs_dim, dtype=np.float32) for _ in range(self.leo_num)]   
                # 拼接
                user_obs_concat = np.concatenate(user_obs)#dim : [user_num * user_obs_dim]
                leo_obs_concat = np.concatenate(leo_obs)#dim : [leo_num * leo_obs_dim]
                v_input = np.concatenate([user_obs_concat, leo_obs_concat]) #dim : [global_obs_dim]
                
                v_inputs[i][j] = torch.from_numpy(v_input).float()

        with torch.no_grad():
            v_inputs = torch.as_tensor(v_inputs, dtype=torch.float32, device=device)
            vs = value_net(v_inputs.reshape(-1, self.global_obs_dim))   #[train_freq * (train_time_slot + 1), 1]
            vs = vs.reshape(self.train_freq, self.train_time_slot + 1, 1)#
        
        #[train_freq, train_time_slot + 1, 1]
        rewards = torch.tensor(reward_array, dtype=torch.float, device=device).unsqueeze(-1)
        #[train_freq, train_time_slot, 1]
        deltas = rewards + self.gamma * vs[:, 1: self.train_time_slot + 1, :] - vs[:, 0: self.train_time_slot, :]
        gae = 0
        advs = torch.zeros([self.train_freq, self.train_time_slot, 1], device=device)
        for t in reversed(range(self.train_time_slot)):
            gae = deltas[:, t] + self.gamma * self.lamda * gae
            advs[:, t] = gae
        #[train_freq, train_time_slot, 1]
        v_targets = advs + vs[:, 0: self.train_time_slot]
        #[train_freq, train_time_slot, 1]
        advs = (advs - advs.mean()) / (advs.std() + 1e-5)
        advs = torch.clamp(advs, -10.0, 10.0)

        #train data -> value network
        v_inputs = v_inputs[:,0:self.train_time_slot].reshape(-1, self.global_obs_dim)
        v_targets = v_targets.reshape([-1, 1])
        v_targets = torch.as_tensor(v_targets, dtype=torch.float32, device=device)
        advs = advs.reshape([-1, 1])

        #train data -> policy network
        user_p_inputs = torch.zeros([self.train_freq, self.train_time_slot, self.user_num, self.user_obs_dim])
        leo_p_inputs = torch.zeros([self.train_freq, self.train_time_slot, self.leo_num, self.leo_obs_dim])
        user_actions = torch.zeros([self.train_freq, self.train_time_slot, self.user_num, self.user_action_dim])
        leo_actions = torch.zeros([self.train_freq, self.train_time_slot, self.leo_num, self.leo_action_dim])
        user_act_logprobs = torch.zeros([self.train_freq, self.train_time_slot, self.user_num, 1])
        leo_act_logprobs = torch.zeros([self.train_freq, self.train_time_slot, self.leo_num, 1])

        for i in range(self.train_freq):
            for j in range(self.train_time_slot):
                for k in range(self.user_num):
                    obs = copy.copy(self.user_obs[i][j][k])
                    user_p_inputs[i][j][k] = torch.tensor(obs, dtype=torch.float)
                    user_actions[i][j][k] = torch.tensor(self.user_actions[i][j][k]).reshape(-1)
                    log_prob = self.user_logprobs[i][j][k]
                    if isinstance(log_prob, torch.Tensor):
                        user_act_logprobs[i][j][k] = log_prob.detach().clone()
                    else:
                        user_act_logprobs[i][j][k] = torch.tensor(log_prob)
                for idx in range(self.leo_num):    
                    obs = copy.copy(self.leo_obs[i][j][idx])
                    leo_p_inputs[i][j][idx] = torch.tensor(obs, dtype=torch.float)
                    leo_actions[i][j][idx] = torch.tensor(self.leo_actions[i][j][idx]).reshape(-1)
                    log_prob = self.leo_logprobs[i][j][idx]
                    if isinstance(log_prob, torch.Tensor):
                        leo_act_logprobs[i][j][idx] = log_prob.detach().clone()
                    else:
                        leo_act_logprobs[i][j][idx] = torch.tensor(log_prob)
        
        user_p_inputs = user_p_inputs.reshape([-1, self.user_num, self.user_obs_dim])
        leo_p_inputs = leo_p_inputs.reshape([-1, self.leo_num, self.leo_obs_dim])
        user_actions = user_actions.reshape([-1, self.user_num, self.user_action_dim])
        leo_actions = leo_actions.reshape([-1, self.leo_num, self.leo_action_dim])
        user_act_logprobs = user_act_logprobs.reshape([-1, self.user_num, 1])
        leo_act_logprobs = leo_act_logprobs.reshape([-1, self.leo_num, 1])

        return v_inputs, v_targets, advs, user_p_inputs, user_actions, user_act_logprobs, leo_p_inputs, leo_actions, leo_act_logprobs
    
    def clear(self):
        """重置缓冲区内容与指针"""
        self.ps = [0, 0]
        self.user_obs = [[None for _ in range(self.train_time_slot + 1)]
                         for _ in range(self.train_freq)]
        self.leo_obs = [[None for _ in range(self.train_time_slot + 1)]
                           for _ in range(self.train_freq)]
        self.user_actions = [[None for _ in range(self.train_time_slot + 1)]
                             for _ in range(self.train_freq)]
        self.leo_actions = [[None for _ in range(self.train_time_slot + 1)]
                               for _ in range(self.train_freq)]
        self.joint_rewards = [[None for _ in range(self.train_time_slot + 1)]
                              for _ in range(self.train_freq)]
        self.user_logprobs = [[None for _ in range(self.train_time_slot + 1)]
                              for _ in range(self.train_freq)]
        self.leo_logprobs = [[None for _ in range(self.train_time_slot + 1)]
                                for _ in range(self.train_freq)]