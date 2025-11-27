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

        self.rollout_buffer = RolloutBuffer(params)
        self.sagin_env = SaginEnv(params, device)

    def reset(self):
        """重置环境，返回初始观测状态"""
        user_obss, leo_obss = self.sagin_env.reset()
        return user_obss, leo_obss
    
    def run(self, e_id):
        """执行一个 episode 的完整过程并收集数据
        Return:
            episode_user_rewards:dim = [step_num, user_num]
            episode_leo_rewards: dim = [step_num, leo_num]
            rewards: total reward, dim = [step_num]"""
        user_obss, leo_obss = self.reset()
        episode_user_rewards = np.zeros(self.user_num)
        episode_leo_rewards = np.zeros(self.leo_num)
        
        for t_id in range(1, self.params.train_time_slot + 1):
            print(f"Episode {e_id} - Time Slot {t_id}/{self.params.train_time_slot}", end='\r', flush=True)
            
            user_acts = []
            leo_acts = []
            user_act_logprobs = []
            leo_act_logprobs = []

             # 用户选择动作
            for i, user_agent in enumerate(self.sagin_env.user_agents):
                user_obs = user_obss[i]
                if not isinstance(user_obs, np.ndarray):
                    user_obs = np.array(user_obs, dtype=np.float32)
                user_act, user_act_logprob = user_agent.choose_action(user_obs)
                user_acts.append(user_act)
                user_act_logprobs.append(user_act_logprob)

            # leo选择动作
            for i, leo_agent in enumerate(self.sagin_env.leo_agents):
                leo_obs = leo_obss[i]
                if not isinstance(leo_obs, np.ndarray):
                    leo_obs = np.array(leo_obs, dtype=np.float32)
                leo_act, leo_act_logprob = leo_agent.choose_action(leo_obs) 
                leo_acts.append(leo_act)
                leo_act_logprobs.append(leo_act_logprob)

            user_actions = user_acts
            leo_actions = leo_acts

            # 环境交互
            next_user_obss, next_leo_obss, user_rewards, leo_rewards, rewards, done, mean_delay = self.sagin_env.step(user_actions, leo_actions)
            episode_leo_rewards += np.array(leo_rewards)  #[leo_num]
            episode_user_rewards += np.array(user_rewards)      #[user_num]
            
            user_obss = [np.array(obs, dtype=np.float32) if not isinstance(obs, np.ndarray) else obs 
                         for obs in user_obss]
            leo_obss = [np.array(obs, dtype=np.float32) if not isinstance(obs, np.ndarray) else obs 
                           for obs in leo_obss]
            # 存储经验
            self.rollout_buffer.store(
                user_obs=user_obss,
                leo_obs=leo_obss, 
                user_actions=user_acts, 
                leo_actions=leo_acts, 
                joint_rewards=rewards, 
                user_logprobs=user_act_logprobs, 
                leo_logprobs=leo_act_logprobs
            )
            
            # 更新状态
            user_obss = next_user_obss
            leo_obss = next_leo_obss
            
            if done:
                break

        next_user_obss = [np.array(obs, dtype=np.float32) if not isinstance(obs, np.ndarray) else obs 
                         for obs in next_user_obss]
        next_leo_obss = [np.array(obs, dtype=np.float32) if not isinstance(obs, np.ndarray) else obs 
                           for obs in next_leo_obss]
        
        self.rollout_buffer.user_obs[self.rollout_buffer.ps[0]][self.params.train_time_slot] = next_user_obss
        self.rollout_buffer.leo_obs[self.rollout_buffer.ps[0]][self.params.train_time_slot] = next_leo_obss
        
        print()  # 换行
        user_mean_reward = episode_user_rewards / self.params.train_time_slot  # [user_num]
        leo_mean_reward = episode_leo_rewards / self.params.train_time_slot  # [leo_num]
        joint_reward = sum(user_mean_reward) + sum(leo_mean_reward)  #

        self.rollout_buffer.finish_episode()

        return episode_user_rewards, episode_leo_rewards, joint_reward, mean_delay