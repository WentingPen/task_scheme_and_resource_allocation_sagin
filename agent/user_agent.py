import torch
from network.user_policy import UserActorNetwork

class Task:
    """"任务定义"""
    def __init__(self, task_id: str, user_id: str, input_data_size: float,
                    output_data_size: float, request_compute: float,
                    delay_constrain: float, task_generation_time):
        self.task_generation_time = task_generation_time  # 任务生成时间 
        self.task_completion_time = 0   # 任务完成时间
        self.task_id = task_id
        self.user_id = user_id
        self.input_data_size = input_data_size  # kB
        self.output_data_size = output_data_size  # kB
        self.request_compute = request_compute  # cycles
        self.delay_constrain = delay_constrain  # ms
        
        self.is_processed = False  #是否已处理
        self.is_transmitted = False  #是否已传输

        self.processed_by = None  # 处理该任务的节点ID

        self.arrive_trans_queue_time = task_generation_time # 到达传输队列时间
        self.start_trans_time = 0 # 开始传输时间
        self.finish_trans_time = 0 # 完成传输时间

        self.arrive_calc_queue_time = 0 # 到达计算队列时间
        self.start_calc_time = 0 # 开始计算时间
        self.finish_calc_time = 0 # 完成计算时间

        self.arrive_delivery_queue_time = 0 # 到达回传队列时间
        self.start_delivery_time = 0 # 开始回传时间
        self.finish_delivery_time = 0 # 完成回传时间

        self.wait_time_to_trans = 0  #传输前等待时间
        self.trans_time = 0  #传输时间
        self.handover_delay = 0  #切换延迟时间
        self.offload_time = 0  #卸载时间
        self.wait_time_to_process = 0  #等待处理时间
        self.compute_time = 0  #处理时间
        self.wait_time_to_delivery = 0  #回传前等待时间
        self.delivery_time = 0  #回传时间

class UserAgent:
    def __init__(self, agent_id, params, device):
        self.agent_id = agent_id
        self.params = params
        self.device = device
        self.env = None

        self.act_net = UserActorNetwork(params).to(self.device)

    def choose_action(self, obs):
        """选择动作,下一时隙选择的卸载节点
            Returns:
                action: int, 下一时隙选择的卸载节点
                action_prob: torch.Tensor, 动作概率分布"""
        with torch.no_grad():        
            obs = torch.tensor(obs, dtype=torch.float32).to(self.device)
            node_select_dist = self.act_net(obs)
            if self.params.user_deterministic:
                action = torch.argmax(node_select_dist).item()
            else:
                action = node_select_dist.sample().item()
            action_log_prob = node_select_dist.log_prob(torch.tensor(action).to(self.device))
            return action, action_log_prob