import numpy as np
from typing import Deque, List
from collections import defaultdict
from agent.user_agent import Task, UserActorNetwork
from util.callback import get_agent_by_env

class LeoEnv:
    def __init__(self, env_id, init_position, all_user_agents, params, device):
        self.env_id = env_id
        self.position = init_position
        self.params = params
        self.device = device
        self.agent = get_agent_by_env(self.env_id)
        self.agent_id = self.env_id.split("_env")[0]  
        self.available_users = all_user_agents  # 可用的用户Agent列表

        self.bandwidth = self.params.leo_bandwidth  # 总带宽资源
        self.compute = self.params.leo_compute  # 总计算资源

        self.connected_users = []  # 当前连接的用户Agent列表
        self.task_to_process = defaultdict(list)  # 待处理任务列表
        self.processed_tasks = []  # 已处理任务列表

    def reset(self):
        """重置环境状态"""
        self.connected_users.clear()
        self.task_to_process.clear()
        self.processed_tasks.clear()
        return self.get_obs()
    
    def get_obs(self): 
        """获取环境观测状态,leo_obs_dim = 3 + user_num * (6)"""
        MAX_OBS_TASK_NUM = 50.0
        MAX_OBS_DATA = 1e3
        MAX_OBS_COMPUTE = 1e6
        POS_SCALE = self.params.grid_size  # 位置归一化尺度
        pos_norm = self.position.copy()
        pos_norm[0] /= self.params.grid_size
        pos_norm[1] /= self.params.grid_size
        pos_norm[2] /= self.params.leo_height # 关键修改：Z轴单独归一化
        
        obs = pos_norm

        for user_agent in self.available_users: # 2. 拼接用户位置信息3×(user_num)
            if user_agent in self.connected_users:
                user_pos_norm = user_agent.env.position.copy()
                user_pos_norm[0] /= self.params.grid_size
                user_pos_norm[1] /= self.params.grid_size
                user_pos_norm[2] /= self.params.leo_height
                obs = np.concatenate([obs, user_pos_norm])
            else:
                obs = np.concatenate([obs, np.array([0, 0, 0])])  # 填充空用户信息

            user_task_queue = self.task_to_process[user_agent.agent_id]  # 3. 拼接用户任务队列信息3 × user_num
            if user_task_queue:
                task_num = len(user_task_queue)/MAX_OBS_TASK_NUM
                total_data = sum(task.input_data_size for task in user_task_queue) / MAX_OBS_DATA
                total_compute = sum(task.request_compute * task.input_data_size for task in user_task_queue) / MAX_OBS_COMPUTE
                obs = np.concatenate([obs, np.array([task_num, total_data, total_compute])])
            else:
                obs = np.concatenate([obs, np.array([0, 0, 0])])  # 填充空任务信息
        return obs
    
    def take_action(self, action, step):
        """执行资源分配动作,动作格式：[[bw_allo_user1, bw_allo_user2,..., compute_allo_user1, compute_allo_user2,...]
        bw_allo: 分配给每个连接用户的带宽数组
        compute_allo: 分配给每个连接用户的计算资源数组
        """
        bw_allocation = action[:self.params.user_num]
        compute_allocation = action[self.params.user_num:]
        if self.agent_id == "leo_0":
            print(f"[{self.agent_id}] BW allocation: {bw_allocation}")
            print(f"[{self.agent_id}] Compute allocation: {compute_allocation}")
        finished_tasks = []
        for idx, user_agent in enumerate(self.available_users):
            
            allocated_bw = bw_allocation[idx]   #分配给用户的带宽
            allocated_compute = compute_allocation[idx] #分配给用户的计算资源
            if user_agent in self.connected_users:
                user_agent.env.process_transmission(    #处理传输
                    allocate_bandwidth=allocated_bw, 
                    current_step=step)
            # 处理计算任务
            if user_agent.agent_id in self.task_to_process or user_agent in self.connected_users:
                self._process_tasks(self.task_to_process[user_agent.agent_id], 
                                allocated_compute, 
                                current_step=step)
        
        finished_tasks = self._deliver_tasks(current_step=step)# 回传已处理任务结果
        return finished_tasks

    def _process_tasks(self, user_task_queue, allo_compute, current_step):
        """处理待处理任务"""
        current_point = current_step
        slot_end_time = current_step + self.params.time_slot_duration
        while user_task_queue and allo_compute > 1e-3:
            task = user_task_queue[0]
            start_calc_time = max(current_point, task.arrive_calc_queue_time)
            required_compute = task.request_compute * task.input_data_size * 1024 * 8  # 任务所需总计算量cycles
            compute_time = required_compute / (allo_compute * self.compute)  # 计算所需时间
            print(f"计算需用时: {compute_time:.2f}s, 分配计算资源: {allo_compute:.4f}, 任务ID: {task.task_id}")
            finish_calc_time = start_calc_time + compute_time
            if finish_calc_time > slot_end_time:
                available_time = slot_end_time - start_calc_time
                if available_time > 0:
                    partial_compute = available_time * allo_compute * self.compute
                    task.input_data_size -= (partial_compute / task.request_compute) / (1024 * 8)
                break  # 当前时隙计算时间不足，跳出循环
            task.start_calc_time = start_calc_time
            task.compute_time = compute_time
            task.finish_calc_time = finish_calc_time
            task.wait_time_to_process = task.start_calc_time - task.arrive_calc_queue_time
            current_point = finish_calc_time
            task.is_processed = True
            completed_task = user_task_queue.pop(0)
            self.processed_tasks.append(completed_task)
            task.arrive_delivery_queue_time = finish_calc_time

    def _deliver_tasks(self, current_step):#TODO:优化方向：不区分时隙，一直连续传输
        """回传已处理任务结果（简化为立即完成回传）"""
        finish_tasks = []
        current_point = current_step
        slot_end_time = current_step + self.params.time_slot_duration
        for task in self.processed_tasks:
            start_delivery_time = max(current_point, task.arrive_delivery_queue_time)
            delivery_time = task.output_data_size / self.params.leo_to_center_rate  # TODO 回传时间
            finish_delivery_time = start_delivery_time + delivery_time
            if finish_delivery_time > slot_end_time:
                break  # 当前时隙回传时间不足，跳出循环
            task.start_delivery_time = start_delivery_time
            task.delivery_time = delivery_time
            task.finish_delivery_time = finish_delivery_time
            task.task_completion_time = task.start_delivery_time + delivery_time
            current_point = finish_delivery_time
            finish_tasks.append(task)
        for task in finish_tasks:
            self.processed_tasks.remove(task)
        return finish_tasks
            
        def update(self):
            """更新环境状态"""
            pass



            
