import numpy as np
from env.sagin_env import SaginEnv
from util.buffer import RolloutBuffer


class Rollout:
    """用于在 SAGIN 环境中执行多步仿真滚动的类"""
    def __init__(self, params, device):
        self.params = params
        self.device = device
        self.user_num = params.user_num
        self.leo_num = params.leo_num
        self.haps_num = params.haps_num 
        self.server_num = self.leo_num + self.haps_num

        self.rollout_buffer = RolloutBuffer(params)
        self.sagin_env = SaginEnv(params, device)

    def reset(self):
        """重置环境，返回初始观测状态"""
        user_obss, server_obss = self.sagin_env.reset()
        return user_obss, server_obss
    
    def run(self, e_id):
        """执行一个 episode 的完整过程并收集数据
        Return:
            episode_user_rewards:dim = [step_num, user_num]
            episode_leo_rewards: dim = [step_num, leo_num]
            rewards: total reward, dim = [step_num]"""
        user_obss, server_obss = self.reset()
        episode_user_rewards = np.zeros(self.user_num)
        episode_leo_rewards = np.zeros(self.leo_num)
        episode_haps_rewards = np.zeros(self.haps_num)
        episode_joint_reward = 0.0
        
        for t_id in range(1, self.params.train_time_slot + 1):
            print(f"Episode {e_id} - Time Slot {t_id}/{self.params.train_time_slot}", end='\r', flush=True)
            
            user_acts = []
            server_acts = []
            user_act_logprobs = []
            server_act_logprobs = []

            # 用户选择动作
            for i, user_agent in enumerate(self.sagin_env.user_agents):
                user_obs = user_obss[i]
                if not isinstance(user_obs, np.ndarray):
                    user_obs = np.array(user_obs, dtype=np.float32)
                user_act, user_act_logprob = user_agent.choose_action(user_obs)
                user_acts.append(user_act)
                user_act_logprobs.append(user_act_logprob)
            
            # Server选择动作
            for i, server_agent in enumerate(self.sagin_env.all_servers_agents):
                server_obs = server_obss[i]
                if not isinstance(server_obs, np.ndarray):
                    server_obs = np.array(server_obs, dtype=np.float32)
                server_act, server_act_logprob = server_agent.choose_action(server_obs) 
                server_acts.append(server_act)
                server_act_logprobs.append(server_act_logprob)

            # 环境交互
            next_user_obss, next_server_obss, user_rewards, leo_rewards, haps_rewards, total_reward, done, mean_delay = self.sagin_env.step(user_acts, server_acts)
            
            episode_user_rewards += np.array(user_rewards)
            episode_leo_rewards += np.array(leo_rewards)
            episode_haps_rewards += np.array(haps_rewards)
            episode_joint_reward += total_reward
            
            user_obss = [np.array(obs, dtype=np.float32) if not isinstance(obs, np.ndarray) else obs for obs in user_obss]
            server_obss = [np.array(obs, dtype=np.float32) if not isinstance(obs, np.ndarray) else obs for obs in server_obss]
            
            # 注意：这里 Buffer 存的是标量平均值，用于 Critic 训练
            self.rollout_buffer.store(
                user_obs=user_obss,
                server_obs=server_obss,
                user_actions=user_acts, 
                server_actions=server_acts,
                user_rewards=np.sum(user_rewards), 
                leo_rewards=np.sum(leo_rewards),
                haps_rewards=np.sum(haps_rewards),
                user_logprobs=user_act_logprobs, 
                server_logprobs=server_act_logprobs,
            )
            user_obss = next_user_obss
            server_obss = next_server_obss
            
            if done:
                break

        # 存储最后一个状态
        next_user_obss = [np.array(obs, dtype=np.float32) if not isinstance(obs, np.ndarray) else obs 
                          for obs in next_user_obss]
        next_server_obss = [np.array(obs, dtype=np.float32) if not isinstance(obs, np.ndarray) else obs 
                            for obs in next_server_obss]
        
        self.rollout_buffer.user_obs[self.rollout_buffer.ps[0]][self.params.train_time_slot] = next_user_obss
        self.rollout_buffer.server_obs[self.rollout_buffer.ps[0]][self.params.train_time_slot] = next_server_obss
        
        print()
        self.rollout_buffer.finish_episode()

        # ### 修改：返回累积的奖励数组
        return episode_user_rewards, episode_leo_rewards, episode_haps_rewards, episode_joint_reward, mean_delay