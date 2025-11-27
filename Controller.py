import numpy as np
import torch
from Rollout import Rollout
from network.global_critic import GlobalCritic
import matplotlib.pyplot as plt
import os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
class Controller:
    def __init__(self, params):
        self.params = params
        self.rollout = Rollout(params, device)
        self.train_episodes = params.train_episodes
        
        # 初始化全局 Critic
        self.global_critic = GlobalCritic(params).to(device)
        self.global_critic.optimize(params)
        
        # 为所有 agents 的策略网络初始化优化器
        for user_agent in self.rollout.sagin_env.user_agents:
            user_agent.act_net.optimize(params)
        
        for leo_agent in self.rollout.sagin_env.leo_agents:
            leo_agent.act_net.optimize(params)

    def plot_rewards_realtime(self, user_episode_rewards, server_episode_rewards, episode_rewards, episode_mean_delays, current_episode):
        """实时绘制奖励曲线
        Args:
            user_episode_rewards: dim = [user_num, episode_num]
            server_episode_rewards: dim = [server_num, episode_num]
            episode_rewards: dim = [episode_num]
            current_episode: 当前的 episode 编号
        """
        os.makedirs("plots_curve", exist_ok=True)
        episodes = np.arange(1, current_episode + 1)
        
        # 绘制用户奖励曲线
        plt.figure(figsize=(10, 6))
        for i in range(user_episode_rewards.shape[0]):
            plt.plot(episodes, user_episode_rewards[i, :current_episode], label=f"user_{i}", marker='o', markersize=3)
        plt.xlabel("Episode", fontsize=12)
        plt.ylabel("User Reward", fontsize=12)
        plt.title(f"User Rewards (Episode 1-{current_episode})", fontsize=14)
        plt.legend(loc='best')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("plots_curve/user_rewards.png", dpi=150)
        plt.close()

        # 绘制服务器奖励曲线
        plt.figure(figsize=(10, 6))
        for i in range(server_episode_rewards.shape[0]):
            plt.plot(episodes, server_episode_rewards[i, :current_episode], label=f"server_{i}", marker='s', markersize=3)
        plt.xlabel("Episode", fontsize=12)
        plt.ylabel("Server Reward", fontsize=12)
        plt.title(f"Server Rewards (Episode 1-{current_episode})", fontsize=14)
        plt.legend(loc='best')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("plots_curve/server_rewards.png", dpi=150)
        plt.close()

        # 绘制总奖励曲线
        plt.figure(figsize=(10, 6))
        plt.plot(episodes, episode_rewards[:current_episode], label="Total Reward", marker='d', markersize=4, color='purple', linewidth=2)
        plt.xlabel("Episode", fontsize=12)
        plt.ylabel("Total Reward", fontsize=12)
        plt.title(f"Total Reward (Episode 1-{current_episode})", fontsize=14)
        plt.legend(loc='best')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("plots_curve/total_rewards.png", dpi=150)
        plt.close()

        #绘制task平均时延曲线
        plt.figure(figsize=(10, 6))
        plt.plot(episodes, episode_mean_delays[:current_episode], label="Mean Delay", marker='x', markersize=4, color='orange', linewidth=2)
        plt.xlabel("Episode", fontsize=12)
        plt.ylabel("Mean Delay", fontsize=12)
        plt.title(f"Mean Delay (Episode 1-{current_episode})", fontsize=14)
        plt.legend(loc='best')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("plots_curve/mean_delay.png", dpi=150)
        plt.close()
        
        print(f"Plots updated and saved at episode {current_episode}")

    def train(self):
        user_episode_rewards = np.zeros((self.params.user_num, self.train_episodes))
        leo_episode_rewards = np.zeros((self.params.leo_num, self.train_episodes))
        episode_rewards = np.zeros(self.train_episodes)
        episode_mean_delays = np.zeros(self.train_episodes)
        for e_id in range(1, self.train_episodes + 1):
            # 运行一个 episode 收集数据
            user_mean_reward, leo_mean_reward, joint_reward, mean_delay = self.rollout.run(e_id)
            user_episode_rewards[:, e_id - 1] = user_mean_reward
            leo_episode_rewards[:, e_id - 1] = leo_mean_reward
            episode_rewards[e_id - 1] = joint_reward
            episode_mean_delays[e_id - 1] = mean_delay

            # 实时绘制奖励曲线
            if e_id % 10 == 0:
                self.plot_rewards_realtime(user_episode_rewards, leo_episode_rewards, episode_rewards, episode_mean_delays, e_id)

            if e_id % self.params.train_freq == 0:
                print(f"\n{'='*60}")
                print(f"Episode {e_id}: Starting training...")
                print(f"{'='*60}")
                
                # 从 buffer 获取训练数据
                train_data = self.rollout.rollout_buffer.get_train_data(self.global_critic)
                
                (v_inputs, v_targets, advs,
                 user_p_inputs, user_actions, user_act_logprobs,
                 leo_p_inputs, leo_actions, leo_act_logprobs) = train_data
                
                # # 计算优势函数
                # with torch.no_grad():
                #     v_pred = self.global_critic(v_inputs)
                # advantages = v_targets - v_pred
                # advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
                advantages = advs 
                
                # 1. 训练全局 Critic
                print("Training Global Critic...")
                self.global_critic.train_global_critic(v_inputs, v_targets)
                
                # 2. 训练所有 User Agents
                print(f"Training {len(self.rollout.sagin_env.user_agents)} User Agents...")
                for i, user_agent in enumerate(self.rollout.sagin_env.user_agents):
                    agent_id = f"user_{i}"
                    user_agent.act_net.train_user_actor(
                        user_id=agent_id,
                        user_obss=user_p_inputs,
                        user_acts=user_actions,
                        user_act_logprobs=user_act_logprobs,
                        advantages=advantages
                    )
                    print(f"  - {agent_id} trained")
                
                # 3. 训练所有 Leo Agents
                print(f"Training {len(self.rollout.sagin_env.leo_agents)} Leo Agents...")
                for i, leo_agent in enumerate(self.rollout.sagin_env.leo_agents):
                    agent_id = f"leo_{i}"
                    leo_agent.act_net.train_leo_actor(
                        leo_id=agent_id,
                        leo_obss=leo_p_inputs,
                        leo_acts=leo_actions,
                        leo_act_logprobs=leo_act_logprobs,
                        advantages=advantages
                    )
                    print(f"  - {agent_id} trained")
                
                # 4. 清空 buffer
                self.rollout.rollout_buffer.clear()
                print(f"Episode {e_id}: Training completed. Buffer cleared.")
                print(f"{'='*60}\n")
                
                self.rollout.rollout_buffer.clear()
        print(f"joiont rewards over {self.train_episodes} episodes: {episode_rewards}")
        return user_episode_rewards, leo_episode_rewards, episode_rewards