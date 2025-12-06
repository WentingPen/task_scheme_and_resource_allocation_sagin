import numpy as np
from collections import defaultdict
from util.callback import get_agent_by_env

class ServerEnv:
    def __init__(self, env_id, init_position, all_user_agents, all_server_agents, params, bandwidth, compute, device):
        self.env_id = env_id
        self.position = init_position
        self.params = params
        self.device = device
        self.agent = get_agent_by_env(self.env_id)
        self.agent_id = self.env_id.split("_env")[0]  
        self.available_users = all_user_agents  # 可用的用户Agent列表
        self.available_servers = [server if server.agent_id != self.agent_id else None for server in all_server_agents]
        self.bandwidth = bandwidth  # 总带宽资源
        self.compute = compute  # 总计算资源

        self.connected_users = []  # 当前连接的用户Agent列表
        self.task_to_process = defaultdict(list)  # 待处理任务列表
        self.processed_tasks = []  # 已处理任务列表

        self.processed_task_count = 0  # 已处理任务计数器
        self.offload_task_count = 0
        self.drop_task_count = 0
        self.delivered_task_count = 0

    def reset(self):
        """重置环境状态"""
        self.connected_users.clear()
        self.task_to_process.clear()
        self.processed_tasks.clear()
        self.processed_task_count = 0
        self.offload_task_count = 0
        self.drop_task_count = 0
        self.delivered_task_count = 0
        self.transed_tasks_count = 0
        
        return self.get_obs()
    
    def get_obs(self): 
        MAX_OBS_TASK_NUM = 100.0
        MAX_OBS_DATA = 1e3
        MAX_OBS_COMPUTE = 1e6
        MAX_DISTANCE = 1000000.0 # 假设最大距离 1000km  
        # 1. 自身位置归一化 3
        pos_norm = self.position.copy()
        pos_norm[0] /= self.params.grid_size
        pos_norm[1] /= self.params.grid_size
        pos_norm[2] /= self.params.leo_height # 关键修改：Z轴单独归一化
        
        obs = pos_norm

        user_dists = []
        for user_agent in self.available_users: # 2. 拼接用户位置信息1×(user_num) 
            if user_agent in self.connected_users:
                dist = np.linalg.norm(user_agent.env.position - self.position)
                norm_dist = dist / MAX_DISTANCE
                user_dists.append(norm_dist)
            else:
                user_dists.append(0)  # 填充空用户信息
        obs = np.concatenate([obs, np.array(user_dists)])
            # 3. 拼接用户在该节点待处理任务信息 3 × user_num
        user_task_infos = []
        for user_agent in self.available_users:
            user_task_queue = self.task_to_process[user_agent.agent_id]  # 3. 拼接用户任务队列信息3 × user_num
            if user_task_queue:
                task_num = len(user_task_queue)/MAX_OBS_TASK_NUM
                total_data = sum(task.input_data_size for task in user_task_queue) / MAX_OBS_DATA
                total_compute = sum(task.request_compute * task.input_data_size for task in user_task_queue) / MAX_OBS_COMPUTE
                user_task_infos.extend([task_num, total_data, total_compute])
            else:
                user_task_infos.extend([0, 0, 0])  # 填充空任务信息

        obs = np.concatenate([obs, np.array(user_task_infos)])

        for server_agent in self.available_servers: # 4. 拼接可用服务器位置信息 3×server_num
            if server_agent is not None:
                server_pos_norm = server_agent.env.position.copy()
                server_pos_norm[0] /= self.params.grid_size
                server_pos_norm[1] /= self.params.grid_size
                server_pos_norm[2] /= self.params.leo_height

                server_task_len = 0 
                for user_idx in range(self.params.user_num):
                    task_queue = server_agent.env.task_to_process.get(f"user_{user_idx}", [])
                    task_len = len(task_queue) 
                    server_task_len += task_len
                
                server_task_len = server_task_len / MAX_OBS_TASK_NUM
                server_info = np.concatenate([server_pos_norm,[server_task_len]])
                obs = np.concatenate([obs, server_info]) # 注意：这里要把 server_info 拼接到 obs 上
            else:
                # 填充空服务器信息 (位置3 + 任务数1 = 4维)
                server_info = np.array([0.0, 0.0, 0.0, 0.0])
                obs = np.concatenate([obs, server_info])

        return obs
    
    def take_action(self, action, step):
        """执行资源分配动作,动作格式：
        [bw_allo_user1, bw_allo_user2,..., 
        compute_allo_user1, compute_allo_user2,..., 
        task_offload_node1, task_offload_node2,...]
        bw_allo: 分配给每个连接用户的带宽数组
        compute_allo: 分配给每个连接用户的计算资源数组
        """
        finished_tasks = []
        if action.ndim > 1: 
            action= action.flatten()

        bw_allocation = action[:self.params.user_num]
        compute_allocation = action[self.params.user_num:2*self.params.user_num]
        offload_nodes = action[2*self.params.user_num:]

        # if self.agent_id == "leo_0" or self.agent_id == "haps_0":
        #     print(f"Server {self.agent_id} action taken at step {step}: bw_alloc={bw_allocation}, compute_alloc={compute_allocation}, offload_nodes={offload_nodes}")

        #1.对要卸载的任务进行卸载操作
        for idx in range(self.params.user_num):
            target_node = offload_nodes[idx]
            if target_node >= 0 and target_node < len(self.available_servers):
                target_server = self.available_servers[int(target_node)]
                if target_server is None:
                    continue
                offload_task_user = self.available_users[idx]
                tasks_to_offload = self.task_to_process[offload_task_user.agent_id]
                self.task_to_process[offload_task_user.agent_id] = []
                target_server.env.task_to_process[offload_task_user.agent_id].extend(tasks_to_offload)
                self.offload_task_count += len(tasks_to_offload)
                for task in tasks_to_offload:
                    task.offload_time += 0.05  #假设固定卸载时间0.05s
                    task.arrive_calc_queue_time = step + task.offload_time

        # 2.为连接的用户分配带宽进行传输
        for idx, user_agent in enumerate(self.available_users):            
            allocated_bw = bw_allocation[idx]   #分配给用户的带宽
            allocated_compute = compute_allocation[idx] #分配给用户的计算资源
            if user_agent in self.connected_users:
                user_agent.env.process_transmission(    #处理传输
                    allocate_bandwidth=allocated_bw, 
                    current_step=step)
        
        #3.为连接的用户分配计算资源进行任务处理
        for idx, user_agent in enumerate(self.available_users):
            # 处理计算任务
            if user_agent.agent_id in self.task_to_process or user_agent in self.connected_users:
                self._process_tasks(self.task_to_process[user_agent.agent_id], 
                                allocated_compute, 
                                current_step=step)
        
        finished_tasks = self._deliver_tasks(current_step=step)# 回传已处理任务结果

        # 检查并丢弃超出队列长度的任务
        for user_idx in range(self.params.user_num):
            task_queue = self.task_to_process.get(f"user_{user_idx}", [])
            task_len = len(task_queue) 
            if task_len > self.params.max_task_queue:
                dropped_tasks = task_len - self.params.max_task_queue
                while len(task_queue) > self.params.max_task_queue:
                    task_queue.pop()
                self.drop_task_count += dropped_tasks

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
            
            # if self.agent_id == "leo_0" or self.agent_id == "haps_0":
            #     print(f"计算需用时: {compute_time:.2f}s, 分配计算资源: {allo_compute:.4f}, 任务ID: {task.task_id}")
            
            finish_calc_time = start_calc_time + compute_time
            if finish_calc_time > slot_end_time:
                available_time = slot_end_time - start_calc_time
                if available_time > 0:
                    partial_compute = available_time * allo_compute * self.compute
                    task.input_data_size -= (partial_compute / task.request_compute) / (1024 * 8)
                    task.compute_time += available_time
                    task.arrive_calc_queue_time = slot_end_time
                break  # 当前时隙计算时间不足，跳出循环
            task.start_calc_time = start_calc_time
            task.compute_time = compute_time
            task.finish_calc_time = finish_calc_time
            task.wait_time_to_process = task.start_calc_time - task.arrive_calc_queue_time
            current_point = finish_calc_time
            task.is_processed = True
            self.processed_task_count += 1
            completed_task = user_task_queue.pop(0)
            self.processed_tasks.append(completed_task)
            task.arrive_delivery_queue_time = finish_calc_time

    def _deliver_tasks(self, current_step):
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
            self.delivered_task_count += 1
        return finish_tasks
            
    def update(self):
        """更新环境状态"""
        self.drop_task_count = 0
        self.offload_task_count = 0
        self.processed_task_count = 0





