import torch
from env.user_env import UserEnv
from agent.user_agent import UserAgent
from env.server_env import ServerEnv
from agent.server_agent import ServerAgent
from util.callback import get_agent_by_env
from util.utils import user_position_generator, leo_position_generator, haps_position_generator
from util.callback import register_agent
from typing import List
import numpy as np

class SaginEnv:
    def __init__(self, params, device):
        self.params = params
        self.device = device        
        self.current_step = 0
        self.user_num = params.user_num
        self.leo_num = params.leo_num
        self.haps_num = params.haps_num
        
        self.finished_tasks = []
        
        # 初始化用户环境
        self.user_agents: List[UserAgent] = []
        self.user_envs: List[UserEnv] = []
        self.leo_agents: List[ServerAgent] = []
        self.leo_envs: List[ServerEnv] = []

        self.haps_agents: List[ServerAgent] = []
        self.haps_envs: List[ServerEnv] = []

        for i in range(self.leo_num):
            leo_agent = ServerAgent(f"leo_{i}", params, device)
            self.leo_agents.append(leo_agent)
            
        for i in range(self.haps_num):
            haps_agent = ServerAgent(f"haps_{i}", params, device)
            self.haps_agents.append(haps_agent)

        self.all_servers_agents = self.leo_agents + self.haps_agents            # 所有可用的LEO和HAPS节点

        # 初始化用户环境
        user_positions = user_position_generator(self.params, self.user_num, self.params.grid_size)
        for i in range(self.user_num):
            agent_id = f"user_{i}"
            user_agent = UserAgent(agent_id, self.params, self.device)
            user_env = UserEnv(env_id=f"{agent_id}_env", init_position=user_positions[i], all_server_agents=self.all_servers_agents, params=self.params, device=self.device)
            register_agent(user_agent, env=user_env)
            self.user_envs.append(user_env)
            self.user_agents.append(user_agent)

        # 初始化LEO环境
        leo_positions = leo_position_generator(self.params, self.leo_num, self.params.grid_size)
        for i in range(self.leo_num):
            env_id = f"leo_{i}_env"
            leo_env = ServerEnv(env_id=env_id, init_position=leo_positions[i], all_user_agents=self.user_agents, 
                             all_server_agents=self.all_servers_agents, params=self.params, 
                             bandwidth=self.params.leo_bandwidth, compute=self.params.leo_compute, device=self.device)
            register_agent(self.leo_agents[i], env=leo_env)
            self.leo_envs.append(leo_env)

        # 初始化HAPS环境
        haps_positions = haps_position_generator(self.params, self.haps_num, self.params.grid_size)
        for i in range(self.haps_num):
            env_id = f"haps_{i}_env"
            haps_env = ServerEnv(env_id=env_id, init_position=haps_positions[i], all_user_agents=self.user_agents, 
                               all_server_agents=self.all_servers_agents, params=self.params, 
                               bandwidth=self.params.haps_bandwidth, compute=self.params.haps_compute, device=self.device)
            register_agent(self.haps_agents[i], env=haps_env)
            self.haps_envs.append(haps_env)


        self.all_servers_envs = self.leo_envs + self.haps_envs
    
    def reset(self):
        """重置环境状态"""
        self.current_step = 0
        self.finished_tasks.clear()
        
        for user_env in self.user_envs:
            user_env.reset()
        for server_env in self.all_servers_envs:
            server_env.reset()
        user_obs, server_obs = self._get_obs()
        return user_obs, server_obs
    
    def _get_obs(self):
        """获取所有环境的观测状态"""
        user_obs = [user_env.get_obs() for user_env in self.user_envs]
        server_obs = [server_env.get_obs() for server_env in self.all_servers_envs]
        return user_obs, server_obs
    
    def step(self, user_actions, server_actions): 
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
            if idx == 0:
                print(f"[User {idx}] 任务队列长度: {len(user_env.task_queue)}, "
                f"连接LEO: {user_env.connected_server.agent_id if user_env.connected_server else 'None'}")

            user_action = user_actions[idx]
            user_env.take_action(user_action)
            

        # 2. server环境执行动作
        for idx, server_env in enumerate(self.all_servers_envs):
            total_tasks = sum(len(server_env.task_to_process[u.agent_id]) for u in server_env.available_users)
            if idx == 0:
                print(f"[Server {idx}] 待处理任务: {total_tasks}, "
                        f"待回传任务: {len(server_env.processed_tasks)}, "
                        f"连接用户数: {len(server_env.connected_users)}")
                
            server_action = server_actions[idx]

            finish_task = server_env.take_action(server_action, step=self.current_step)
            for task in finish_task:
                task.processed_by = server_env.agent_id  # 记录处理该任务的节点ID
            print(f"[LEO {idx}] 本步完成任务数: {len(finish_task)}")
            self.finished_tasks.extend(finish_task)
        
        # 2. 获取下一状态
        user_obs, server_obs = self._get_obs()
        user_reward, leo_reward, haps_reward, total_reward, mean_delay = self.get_rewards(self.finished_tasks)
        
        if self.current_step >= self.params.train_time_slot:
            done = True
        else:
            done = False
        
        for user_env in self.user_envs:
            user_env.update(self.current_step)

        for server_env in self.all_servers_envs:
            server_env.update()

        return user_obs, server_obs, user_reward, leo_reward, haps_reward, total_reward, done, mean_delay
    
    def get_rewards(self, finished_tasks):
        """计算所有智能体的回报"""
        total_reward = 0
        user_rewards = []
        leo_rewards =  []
        haps_rewards = []


        w_connect = 0.1     # 连接奖励权重
        w_trans = 0.1       # 传输奖励权重
        penalty_max = -10  # 最大超时惩罚
        penalty_drop = -20.0 # 任务丢弃惩罚

        # 1. 计算基础奖励
        for user_env in self.user_envs:
            reward = 0
            reward += user_env.transed_tasks_count * 0.1
            reward += penalty_drop * user_env.drop_task_count
            if user_env.connected_server is not None:     
                reward += w_connect
            if user_env.curr_trans_rate > 1e-3 and user_env.task_queue:
                reward += w_trans
            user_rewards.append(reward)

        for leo_env in self.leo_envs:
            reward = 0
            reward +=  leo_env.processed_task_count * 0.1
            reward += leo_env.delivered_task_count * 0.1
            reward += penalty_drop * leo_env.drop_task_count
            leo_rewards.append(reward)
        
        for haps_env in self.haps_envs:
            reward = 0
            reward +=  haps_env.processed_task_count * 0.1
            reward += haps_env.delivered_task_count * 0.1
            reward += penalty_drop * haps_env.drop_task_count
            haps_rewards.append(reward)

        tasks_delay = 0

        # 2. 计算任务完成奖励
        for task in finished_tasks:
            finish_reward = 10
            total_delay = (task.wait_time_to_trans + 
                           task.trans_time + 
                           task.handover_delay + 
                           task.wait_time_to_process + 
                           task.compute_time + 
                           task.wait_time_to_delivery + 
                           task.delivery_time +
                           task.offload_time)
            tasks_delay += total_delay

            if total_delay < task.delay_constrain:
                delay_reward = 10.0 * (1 - total_delay / task.delay_constrain)
            else:
                ratio = total_delay / task.delay_constrain
                delay_reward = max(penalty_max, -10.0 * (ratio - 1.0)) 

            single_reward = finish_reward + delay_reward

            try:
                u_idx = int(task.user_id.split('_')[-1])
                if 0 <= u_idx < len(user_rewards):
                    user_rewards[u_idx] += single_reward * 0.7
            except Exception: pass
            
            try:
                agent_id = task.processed_by
                if agent_id.startswith("leo_"):
                    l_idx = int(agent_id.split('_')[-1])
                    if 0 <= l_idx < len(leo_rewards):
                        leo_rewards[l_idx] += single_reward * 0.3
                elif agent_id.startswith("haps_"):
                    h_idx = int(agent_id.split('_')[-1])
                    if 0 <= h_idx < len(haps_rewards):
                        haps_rewards[h_idx] += single_reward * 0.3
            except Exception: pass

        total_reward = np.sum(user_rewards) + np.sum(leo_rewards) + np.sum(haps_rewards)            
        mean_delay = tasks_delay / len(finished_tasks) if finished_tasks else 0
        return user_rewards, leo_rewards, haps_rewards, total_reward, mean_delay