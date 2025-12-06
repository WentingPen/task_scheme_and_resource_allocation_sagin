from Controller import Controller
from config.params import get_params
import traceback

if __name__ == "__main__":
    params = get_params()

    
    try:
        controller = Controller(params)
        user_episode_rewards, leo_episode_rewards, episode_rewards = controller.train()
        print("训练完成！")
    except Exception as e:
        print(f"训练出错: {e}")
        traceback.print_exc()  