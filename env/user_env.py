import numpy as np
from typing import List
from agent.user_agent import Task
from util.callback import get_agent_by_env
from collections import deque

class UserEnv:
    def __init__(self, env_id, init_position, all_leo_agents, params, device):
        self.env_id = env_id
        self.position = init_position
        self.params = params
        self.device = device

        self.trans_power = self.params.user_trans_power
        self.agent = get_agent_by_env(self.env_id)
        self.agent_id = self.env_id.split("_env")[0]
        self.available_leo = all_leo_agents  # 可用的服务器Agent列表
        self.connected_leo = None  # 当前连接的服务器Agent
        self.last_connected_leo = None  # 上一个连接的服务器Agent

        self.task_queue = deque()
        self.completed_tasks = []

        self.curr_trans_rate = 0.0
        self.handover_delay = 0.0

    def trans_rate(self,allocate_bandwidth):
        """计算当前用户的传输速率
        rate = bandwidth * log2(1 + (power * path_loss) / noise)
        """
        if self.connected_leo is None or allocate_bandwidth <= 0:
            return 0.0
        actual_bandwidth = allocate_bandwidth * self.params.leo_bandwidth
        distance = np.linalg.norm(self.position - self.connected_leo.env.position)
        frequency = 20e9 
        c = 3e8 # 光速
        # 转换为波长 lambda = c / f
        wavelength = c / frequency
        path_loss = (wavelength / (4 * np.pi * distance)) ** 2
        antenna_gain = 3.16e6
        channel_gain = path_loss * antenna_gain * self.params.channel_gain_base
        # Noise = N0 * Bandwidth
        noise = self.params.noise_power * actual_bandwidth
        snr = (self.trans_power * channel_gain) / (noise + 1e-16)
        # 5. 香农公式计算速率 (bps)
        rate_bps = actual_bandwidth * np.log2(1 + snr)
        
        # 转换为 KB/s
        rate_kbs = rate_bps / 8 / 1024

        print(f"    [{self.agent_id}] 连接到 {self.connected_leo.env.env_id}, 距离: {distance:.2f} m, SNR: {snr:.2f}, 带宽: {actual_bandwidth:.2f} Hz, 速率: {rate_kbs:.2f} KB/s")
        return rate_kbs  # 转换为KB/s

        
    def generate_task(self, current_step):
        """生成tasks"""
        tasks = []
        num_tasks = self.params.task_generate_num
        for i in range(1, num_tasks+1):
            task_id = f"{self.agent_id}_task_{current_step}_{i}"
            try:
                new_task = Task(
                    task_id=task_id,
                    user_id=self.agent_id,
                    input_data_size=self.params.task_input_data_size,#输入数据大小kb
                    output_data_size=self.params.task_output_data_size,#kb
                    request_compute=self.params.request_compute_cycle, #cycle/bit
                    delay_constrain=self.params.delay_constrain,
                    task_generation_time=current_step,
                )
                tasks.append(new_task)
            except Exception as e:
                print(f"Error in generating task")
        return tasks
    
    def add_tasks_to_queue(self, tasks: List[Task]):
        """将生成的任务添加到任务队列"""
        self.task_queue.extend(tasks)

    def reset(self):
        """充值用户环境"""
        self.task_queue.clear()
        self.connected_leo = None
        self.last_connected_leo = None
        self.curr_trans_rate = 0.0
        self.handover_delay = 0.0
        init_tasks = self.generate_task(current_step=0)
        self.add_tasks_to_queue(init_tasks)
        obs = self.get_obs()
        return obs
    

    def get_obs(self):
        """获取当前环境的观测值"""
        MAX_OBS_TASK_NUM = 50.0
        MAX_OBS_DATA = 1e3
        MAX_OBS_COMPUTE = 1e6
        POS_SCALE = self.params.grid_size  # 位置归一化尺度

        # 1. 初始化观测数组，从位置信息开始 3
        pos_norm = self.position.copy()
        pos_norm[0] /= self.params.grid_size
        pos_norm[1] /= self.params.grid_size
        
        obs = pos_norm
        # 2. 拼接基础信息
        basic_info = np.array([
            len(self.task_queue) / MAX_OBS_TASK_NUM,
            sum(task.input_data_size for task in self.task_queue) / MAX_OBS_DATA,
            sum((task.request_compute * task.input_data_size) for task in self.task_queue) / MAX_OBS_COMPUTE
        ])
        obs = np.concatenate([obs, basic_info])#6
        
        # 3. 拼接可用服务器位置信息
        for i in range(self.params.leo_num):#3×leo_num
            if i < len(self.available_leo):
                leo = self.available_leo[i]
                leo_pos_norm = leo.env.position.copy()
                leo_pos_norm[0] /= self.params.grid_size
                leo_pos_norm[1] /= self.params.grid_size
                leo_pos_norm[2] /= self.params.leo_height
                obs = np.concatenate([obs, leo_pos_norm]) 
            else:
                obs = np.concatenate([obs, np.array([0, 0, 0])])  # 填充空服务器信息
        return obs
    
    def take_action(self, action):
        """执行动作，选择卸载节点
        action: int, 选择的卸载节点索引
        """
        node_idx = action
        self.last_connected_leo = self.connected_leo
        target_leo = None
        if node_idx < len(self.available_leo):
            target_leo = self.available_leo[node_idx]
        
        if target_leo != self.last_connected_leo:
            if self.last_connected_leo is not None:
                self.last_connected_leo.env.connected_users.remove(self.agent) #断开之前连接的leo服务器
            
            if target_leo is not None:
                target_leo.env.connected_users.append(self.agent) #连接到leo服务器
            self.connected_leo = target_leo

            if self.last_connected_leo is not None and self.connected_leo is not None:
                self.handover_delay = self.params.handover_delay
            else:
                self.handover_delay = 0.0
        else:
            self.handover_delay = 0.0
            self.connected_leo = target_leo
    
    def process_transmission(self, allocate_bandwidth, current_step):
        """
        处理任务传输：
        1. 计算传输速率
        2. 更新队列中任务的等待时间和传输时间
        3. 将完成传输的任务移交给LEO"""
        self.curr_trans_rate = self.trans_rate(allocate_bandwidth)

        print(f"  [{self.agent_id}] 传输速率: {self.curr_trans_rate:.2f} KB/s, "
          f"分配带宽: {allocate_bandwidth:.4f}, "
          f"切换延迟: {self.handover_delay:.2f}s")
        if self.curr_trans_rate <= 1e-3 or self.connected_leo is None:
            return

        available_start_time = current_step + self.handover_delay
        slot_end_time = current_step + self.params.time_slot_duration
        current_point = available_start_time

        while self.task_queue:
            task = self.task_queue[0]
            
            trans_duration = task.input_data_size / self.curr_trans_rate    #传输所需时间
            start_trans_time = max(current_point, task.arrive_trans_queue_time)
            if task.start_trans_time == 0:
                task.start_trans_time = start_trans_time
            finish_time = start_trans_time + trans_duration
            if finish_time > slot_end_time:
                time_available = slot_end_time - start_trans_time
                if time_available > 0:
                    partial_data_size = time_available * self.curr_trans_rate
                    task.input_data_size -= partial_data_size
                    task.trans_time += time_available
                break  # 当前时隙传输时间不足，跳出循环

            task.finish_trans_time = finish_time
            task.wait_time_to_trans = task.start_trans_time - task.task_generation_time
            task.trans_time += trans_duration
            task.handover_delay += self.handover_delay  
            task.is_transmitted = True
            task.arrive_calc_queue_time = task.finish_trans_time
            current_point = task.finish_trans_time
            completed_task = self.task_queue.popleft()
            #传输完的task加入到待处理列表
            self.connected_leo.env.task_to_process[self.agent.agent_id].append(completed_task)

    def update(self, current_step):
        """更新环境状态，生成新任务"""
        new_tasks = self.generate_task(current_step)
        self.add_tasks_to_queue(new_tasks)



