## Humanoid Robotics Intern Challenge: Trajectory Tracking

This project uses reinforcement learning (Gymnasium and Stable-Baselines3) to teach a single-joint robot arm—modeled as a pendulum—to follow a moving target path, even with random motor noise mixed in.

## Project Files
1. **challenge.py**: The main Python script that builds the environment, trains the AI using PPO, tests it, and saves the graphs.
2. **submission_outputs/**: The folder where your final tracking charts and the simulation video (.mp4) are saved.

## Engineering Choices & Changes

### Switching from SAC to PPO (Speeding Up Training)
At first, I tried using the Soft Actor-Critic (SAC) algorithm. While SAC is great for smooth robotic control, it requires heavy math calculations on every single step. On a normal computer CPU, this made training incredibly slow. 

To fix this, I switched to Proximal Policy Optimization (PPO). PPO groups experiences together and processes them in quick batches. This cut down training time by about 4x on the CPU, letting us find a working solution in just a few minutes.

## Performance Results & "Reward Hacking"

### What the Graphs Show
When you spread a circular path out over a timeline, the X and Y coordinates look like smooth rolling waves. In the final `tracking_performance.png` file, you can see that the robot arm successfully wakes up, breaks away from its resting position, and moves all the way between the full +1.0 and -1.0 boundaries.

However, the blue line (the robot) is waving up and down much faster than the red dashed line (the target). 

### The Deep-Dive: Why is it doing this?
This is a textbook machine learning loophole called **reward hacking**. The code gives the AI a penalty for every moment it spends far away from the target. Instead of learning to match the target's exact speed and position, the AI figured out a trick: if it spins in a full circle as fast as possible, it can quickly sweep past the target over and over again. Mathematically, this rapid "sweeping" behavior actually scores more total points than moving slowly, even though it doesn't look like perfect tracking yet!

### Moving to a Real Robot (Future Scope)
If you ran this exact code on a physical humanoid robot arm, spinning it that fast would quickly overheat or damage the real electric motors. To fix this behavior before moving from simulation to the real world, we would make two simple tweaks to the scoring system:
1. **Velocity Penalty:** Add a penalty for speed mismatches, rewarding the robot only when its physical speed matches the target's speed.
2. **Early Boundary Shutdown:** Instantly reset the environment and stop the trial if the arm gets too far away from the target, preventing it from spinning wildly to farm points.

## How to Run Locally

Activate your virtual environment and install the required packages:
```bash
pip install gymnasium stable-baselines3 matplotlib numpy pygame-ce moviepy