import torch
from env.leo_env import LeoEnv
from env.user_env import UserEnv
from agent.leo_agent import LeoAgent
from agent.user_agent import UserAgent
from util.callback import get_agent_by_env
from util.utils import user_position_generator, leo_position_generator
from util.callback import register_agent
from typing import List

class SaginEnv:
    def __init__(self, params, device):
        self.params = params
        self.device = device        
        self.current_step = 0
        self.user_num = params.user_num
        self.leo_num = params.leo_num
        
        self.finished_tasks = []
        
        # 初始化用户环境
        self.user_agents: List[UserAgent] = []
        self.user_envs: List[UserEnv] = []
        self.leo_agents: List[LeoAgent] = []
        self.leo_envs: List[LeoEnv] = []

        for i in range(self.leo_num):
            leo_agent = LeoAgent(f"leo_{i}", params, device)
            self.leo_agents.append(leo_agent)
        
        leo_positions = leo_position_generator(self.params, self.leo_num, self.params.grid_size)
        for i in range(self.leo_num):
            env_id = f"leo_{i}_env"
            leo_env = LeoEnv(env_id=env_id, init_position=leo_positions[i], all_user_agents=self.user_agents, params=self.params, device=self.device)
            register_agent(self.leo_agents[i], env=leo_env)
            self.leo_envs.append(leo_env)

        user_positions = user_position_generator(self.params, self.user_num, self.params.grid_size)
        for i in range(self.user_num):
            agent_id = f"user_{i}"
            user_agent = UserAgent(agent_id, self.params, self.device)
            user_env = UserEnv(env_id=f"{agent_id}_env", init_position=user_positions[i], all_leo_agents=self.leo_agents, params=self.params, device=self.device)
            register_agent(user_agent, env=user_env)
            self.user_envs.append(user_env)
            self.user_agents.append(user_agent)
    
    def reset(self):
        """重置环境状态"""
        self.current_step = 0
        self.finished_tasks.clear()
        for leo_env in self.leo_envs:
            leo_env.reset()
        for user_env in self.user_envs:
            user_env.reset()
        user_obs, leo_obs = self._get_obs()
        return user_obs, leo_obs
    
    def _get_obs(self):
        """获取所有环境的观测状态"""
        leo_obs = [leo_env.get_obs() for leo_env in self.leo_envs]
        user_obs = [user_env.get_obs() for user_env in self.user_envs]
        return user_obs, leo_obs
    
    def step(self, user_actions, leo_actions):
        """执行一个时间步，
        args：
            actions: {agent_id: action}
        Returns:
            next_obs:下一状态
            rewards:各智能体的回报
            done:是否结束
        """
        self.finished_tasks.clear()
        self.current_step += 1
        # 1. 用户环境执行动作
        for idx, user_env in enumerate(self.user_envs):
            print(f"[User {idx}] 任务队列长度: {len(user_env.task_queue)}, "
              f"连接LEO: {user_env.connected_leo.agent_id if user_env.connected_leo else 'None'}")

            user_action = user_actions[idx]
            user_env.take_action(user_action)
            user_env.update(self.current_step)
        
        for idx, leo_env in enumerate(self.leo_envs):
            total_tasks = sum(len(leo_env.task_to_process[u.agent_id]) for u in leo_env.available_users)
            print(f"[LEO {idx}] 待处理任务: {total_tasks}, "
                f"待回传任务: {len(leo_env.processed_tasks)}, "
                f"连接用户数: {len(leo_env.connected_users)}")
            leo_action = leo_actions[idx]
            finish_task =leo_env.take_action(leo_action, step=self.current_step)
            print(f"[LEO {idx}] 本步完成任务数: {len(finish_task)}")
            self.finished_tasks.extend(finish_task)
        
        # 2. 获取下一状态
        user_obs, leo_obs = self._get_obs()
        user_reward, leo_reward, reward, mean_delay = self.get_rewards(self.finished_tasks)

        if self.current_step >= self.params.train_time_slot:
            done = True
        else:
            done = False

        return user_obs, leo_obs, user_reward, leo_reward, reward, done, mean_delay
    
    def get_rewards(self, finished_tasks):
        """计算所有智能体的回报"""
        total_reward = 0
        user_rewards = []
        for user_env in self.user_envs:
            reward = 0
            reward += - len(user_env.task_queue) * 0.1  # 任务队列长度惩罚            
            user_rewards.append(reward)
    
        leo_rewards = []
        for leo_env in self.leo_envs:
            reward = 0
            reward += - len(leo_env.processed_tasks) * 0.1  # 待回传任务惩罚       
            task_to_process_len = sum(len(leo_env.task_to_process[user_agent.agent_id]) for user_agent in leo_env.available_users)            
            reward += - task_to_process_len * 0.1
            leo_rewards.append(reward)

        total_reward = sum(user_rewards) + sum(leo_rewards)
        tasks_delay = 0

        for task in finished_tasks:
            finish_reward = 20.0
            total_delay = (task.wait_time_to_trans + 
                           task.trans_time + 
                           task.handover_delay + 
                           task.wait_time_to_process + 
                           task.compute_time + 
                           task.wait_time_to_delivery + 
                           task.delivery_time)
            tasks_delay += total_delay

            if total_delay < task.delay_constrain:
                delay_reward = 20 * (1 - total_delay / task.delay_constrain)
            else:
                # 限制最大惩罚为 -20
                ratio = total_delay / task.delay_constrain
                delay_reward = -20 * min(ratio - 1, 1.0) 
            single_reward = finish_reward + delay_reward
            total_reward += single_reward
            try:
                u_idx = int(task.user_id.split('_')[-1])
                if 0 <= u_idx < len(user_rewards):
                    user_rewards[u_idx] += single_reward
            except:
                pass
            
        mean_delay = tasks_delay / len(finished_tasks) if finished_tasks else 0
        
        return user_rewards, leo_rewards, total_reward, mean_delay

            