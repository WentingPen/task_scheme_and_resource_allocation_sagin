import argparse

def get_params():
    parser = argparse.ArgumentParser(description="Simulation Parameters")

    # -------- Core RL settings --------
    parser.add_argument("--train_episodes", type=int, default=5000, help="Total training episodes")
    parser.add_argument("--train_freq", type=int, default=5, help="Episodes per policy update")
    parser.add_argument("--train_time_slot", type=int, default=200, help="Time slots per episode")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    parser.add_argument("--lamda", type=float, default=0.95, help="GAE smoothing factor")
    parser.add_argument("--max_step", type=int, default=200, help="Max env steps per episode")
    parser.add_argument("--epochs", type=int, default=3, help="Optimization epochs per update")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size for optimization")
    parser.add_argument("--values_grad_norm", type=float, default=0.5, help="Gradient clipping for value network")
    parser.add_argument("--clip_param", type=float, default=0.1, help="PPO clipping parameter")
    parser.add_argument("--max_grad_norm", type=float, default=0.5, help="Max gradient norm for clipping")
    
    # -------- Agent behaviour flags --------
    parser.add_argument("--user_deterministic", action="store_true", default=False,
                        help="Use deterministic sampling for user agents")
    parser.add_argument("--req_determininstic", action="store_true", default=False,
                        help="Use deterministic sampling for leo agents")

    # -------- System topology --------
    parser.add_argument("--user_num", type=int, default=5, help="Number of user agents")
    parser.add_argument("--leo_num", type=int, default=2, help="Number of leo agents")
    parser.add_argument("--haps_num", type=int, default=2, help="Number of haps agents")
    parser.add_argument("--grid_size", type=float, default=10e3, help="Environment side length (m)")
    parser.add_argument("--leo_height", type=float, default=900e3, help="leo altitude (m)")
    parser.add_argument("--handover_delay", type=float, default=0.1, help="Handover delay (s)")
    # -------- User parameters --------
    parser.add_argument("--user_storage", type=float, default=100.0, help="User storage capacity (kB)")
    parser.add_argument("--user_bandwidth", type=float, default=20e6, help="User uplink bandwidth (Hz)")
    parser.add_argument("--user_trans_power", type=float, default=1.0, help="User transmit power (W)")
    parser.add_argument("--task_generate_num", type=int, default=8, help="Tasks generated per time-slot")

    # -------- leo parameters --------
    parser.add_argument("--leo_storage", type=float, default=5000.0, help="leo storage capacity (kB)")
    parser.add_argument("--leo_bandwidth", type=float, default=5e8, help="leo total bandwidth (Hz)")
    parser.add_argument("--leo_trans_power", type=float, default=1.0, help="leo transmit power (W)")
    parser.add_argument("--leo_compute", type=float, default=15e9, help="leo compute resource (Hz)")
    parser.add_argument("--power_mse_coef", type=float, default=1.0, help="Coefficient for power MSE loss")
    parser.add_argument("--bw_mse_coef", type=float, default=1.0, help="Coefficient for bandwidth MSE loss")
    parser.add_argument("--compute_mse_coef", type=float, default=1.0, help="Coefficient for compute MSE loss")
    # -------- haps parameters --------
    parser.add_argument("--haps_storage", type=float, default=20000.0, help="haps storage capacity (kB)")
    parser.add_argument("--haps_bandwidth", type=float, default=15e8, help="haps total bandwidth (Hz)")
    parser.add_argument("--haps_trans_power", type=float, default=1.0, help="haps transmit power (W)")
    parser.add_argument("--haps_compute", type=float, default=20e9, help="haps compute resource (Hz)")
    parser.add_argument("--haps_height", type=float, default=25e3, help="haps altitude (m)")
    
    #-------- Task parameters --------
    parser.add_argument("--task_input_data_size", type=float, default=100.0, help="Minimum task input data size (kB)")
    parser.add_argument("--task_output_data_size", type=float, default=20.0, help="Maximum task input data size (kB)")
    parser.add_argument("--request_compute_cycle", type=float, default=800.0, help="Computation cycles required per bit")
    parser.add_argument("--delay_constrain", type=float, default=1.5, help="Task delay constraint (s)")
    parser.add_argument("--max_task_queue", type=int, default=20, help="Maximum task queue length per user")
    # -------- Observation / action dimensions --------
    parser.add_argument("--user_obs_dim", type=int, default=22, help="User observation dimension")
    parser.add_argument("--server_obs_dim", type=int, default=39, help="Unified server observation dimension")
    parser.add_argument("--user_action_dim", type=int, default=1, help="User action dimension")
    parser.add_argument("--server_action_dim", type=int, default=15, help="Unified server action dimension")
    parser.add_argument("--queue_branch_dim", type=int, default=4, help="Branching dimension for queue selection logits")
    parser.add_argument("--channel_gain_base", type=float, default=1, help="Base channel gain")
    parser.add_argument("--noise_power", type=float, default=1e-20, help="Noise power (W)")

    # -------- Network architecture --------
    parser.add_argument("--critic_hid_dim", type=int, nargs="+", default=[512, 512],
                        help="Hidden sizes for critic network")
    parser.add_argument("--user_hid_dim", type=int, nargs="+", default=[512, 512],
                        help="Hidden sizes for user actor network")
    parser.add_argument("--leo_hid_dim", type=int, nargs="+", default=[512, 512],
                        help="Hidden sizes for leo actor network")
    parser.add_argument("--haps_hid_dim", type=int, nargs="+", default=[512, 512],
                        help="Hidden sizes for haps actor network")
    parser.add_argument("--critic_lr", type=float, default=1e-4, help="Learning rate for critic network")
    parser.add_argument("--user_actor_lr", type=float, default=1e-4, help="Learning rate for user actor network")
    parser.add_argument("--leo_actor_lr", type=float, default=1e-4, help="Learning rate for leo actor network")
    parser.add_argument("--haps_actor_lr", type=float, default=1e-4, help="Learning rate for haps actor network")
    
    # --- 新增：Server Actor 的学习率 ---
    parser.add_argument("--server_actor_lr", type=float, default=1e-4, help="Learning rate for unified server actor network")
    
    parser.add_argument("--time_slot_duration", type=float, default=1.0, help="Duration of each time slot (s)")
    parser.add_argument("--entropy_coef", type=float, default=0.05, help="Entropy coefficient for exploration")
    # -------- Network dimensions --------
        
    # Critic network
    parser.add_argument("--global_obs_dim", type=int, default=222, help="Global observation dimension")

    # -------- Miscellaneous --------
    parser.add_argument("--model_save_path", type=str, default="./saved_models", help="Checkpoint directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--leo_to_center_rate", type=float, default=1e6, help="Rate of leo moving towards center")
    parser.add_argument("--haps_to_center_rate", type=float, default=5e6, help="Rate of haps moving towards center")
    params = parser.parse_args()
    return params