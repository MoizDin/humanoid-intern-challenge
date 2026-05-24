import os
import collections
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from gymnasium.wrappers import RecordVideo
import matplotlib.pyplot as plt
from stable_baselines3 import PPO

#Set up a circular target path over time using sine and cosine
def get_target_position(t):
    x = np.cos(t)
    y = np.sin(t)
    return np.array([x, y]) 

#Environment to handle the tracking task
class TrajectoryTrackingEnv(gym.Env):
    def __init__(self, render_mode=None):
        super().__init__()
        #We use the standard pendulum simulator as our base robot arm
        self.underlying_env = gym.make("Pendulum-v1", render_mode=render_mode)
        self.action_space = self.underlying_env.action_space
        
        #Our observation tracks arm position, target position, and the error across 3 time steps
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(6 * 3,), dtype=np.float32)
        
        self.history = collections.deque(maxlen=3)
        self.time_step = 0.0
        self.prev_action = np.zeros(self.action_space.shape)
        self.render_mode = render_mode

    #Combines current data with past history to help the model notice trends
    def _get_obs(self, current_ee_pos, target_pos):
        error = target_pos - current_ee_pos
        step_obs = np.concatenate([current_ee_pos, target_pos, error])
        
        while len(self.history) < 3:
            self.history.append(step_obs)
        self.history.append(step_obs)
        return np.concatenate(list(self.history))

    #Runs one physics step inside the simulator
    def step(self, action):
        self.time_step += 0.05
        
        #Add minor random noise to actions to simulate real world hardware errors
        noise = np.random.normal(0, 0.05, size=action.shape)
        noisy_action = action + noise
        
        obs_raw, _, _, _, info = self.underlying_env.step(noisy_action)
        
        #Find the exact position of the arm tip
        current_ee_pos = np.array([obs_raw[0], obs_raw[1]]) 
        target_pos = get_target_position(self.time_step)
        
        #Calculate tracking errors and movement jerkiness
        tracking_error = np.linalg.norm(target_pos - current_ee_pos)
        action_jerk = np.linalg.norm(action - self.prev_action)
        
        #Give a high reward for closing the distance and a penalty for shaking
        reward = -2.0 * tracking_error - 0.2 * action_jerk
        
        self.prev_action = action
        new_obs = self._get_obs(current_ee_pos, target_pos)
        terminated = self.time_step >= 10.0
        
        return new_obs, reward, terminated, False, {"ee_pos": current_ee_pos, "target_pos": target_pos}

    #Resets the simulation to the beginning state
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.time_step = 0.0
        self.prev_action = np.zeros(self.action_space.shape)
        self.history.clear()
        
        obs_raw, info = self.underlying_env.reset()
        current_ee_pos = np.array([obs_raw[0], obs_raw[1]])
        target_pos = get_target_position(0.0)
        
        return self._get_obs(current_ee_pos, target_pos), info
        
    def render(self):
        return self.underlying_env.render()

    def close(self):
        self.underlying_env.close()


if __name__ == "__main__":
    output_dir = "./submission_outputs"
    os.makedirs(output_dir, exist_ok=True)

    print("Phase 1: Training the Reinforcement Learning Tracking Agent...")
    train_env = TrajectoryTrackingEnv()
    
    #Create a fresh PPO agent with standard parameters
    model = PPO("MlpPolicy", train_env, verbose=1, learning_rate=1e-3, n_steps=2048, batch_size=64)
    
    #Run training for 100k steps so it learns how to stay on track
    model.learn(total_timesteps=100000) 
    
    model.save("tracking_policy")
    train_env.close()
    print("Training complete. Fresh Policy model saved!")

    print("\nPhase 2: Recording Evaluation Video via RecordVideo...")
    eval_env = TrajectoryTrackingEnv(render_mode="rgb_array")
    eval_env = RecordVideo(
        eval_env, 
        video_folder=output_dir, 
        episode_trigger=lambda episode_id: True,
        video_length=0
    )
    
    obs, info = eval_env.reset()
    terminated = False
    
    target_positions = []
    actual_positions = []
    
    #Test the trained model and save its tracking coordinates
    while not terminated:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, step_info = eval_env.step(action)
        eval_env.render()
        
        if "target_pos" in step_info:
            target_positions.append(step_info["target_pos"])
            actual_positions.append(step_info["ee_pos"])
            
    eval_env.close()
    print("Video recording saved successfully!")

    print("\nPhase 3: Generating Performance Plots...")
    targets = np.array(target_positions)
    actuals = np.array(actual_positions)
    
    plt.figure(figsize=(12, 5))
    
    #Draw the X axis performance chart
    plt.subplot(1, 2, 1)
    plt.plot(targets[:, 0], label="Target Track (X)", linestyle="--", color="crimson", lw=2)
    plt.plot(actuals[:, 0], label="Robot End-Effector (X)", color="dodgerblue", lw=2)
    plt.title("X-Axis Position Tracking Accuracy")
    plt.xlabel("Time Steps")
    plt.ylabel("Position Coordinates")
    plt.legend()
    plt.grid(True)
    
    #Draw the Y axis performance chart
    plt.subplot(1, 2, 2)
    plt.plot(targets[:, 1], label="Target Track (Y)", linestyle="--", color="crimson", lw=2)
    plt.plot(actuals[:, 1], label="Robot End-Effector (Y)", color="dodgerblue", lw=2)
    plt.title("Y-Axis Position Tracking Accuracy")
    plt.xlabel("Time Steps")
    plt.ylabel("Position Coordinates")
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "tracking_performance.png"))
    print("Success:Performance plot saved successfully!")
