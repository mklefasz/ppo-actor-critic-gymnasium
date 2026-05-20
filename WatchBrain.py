import gymnasium as gym
import torch
from PPOBRAIN import PPOModule
 
env = gym.make("LunarLander-v3", render_mode="human")

smart_brain = PPOModule(8, 4)

smart_brain.load_state_dict(torch.load("smart_lunar_lander.pth"))

observation, info = env.reset()
terminated = False
truncated = False

print("Enjoy the show!")

 
while not (terminated or truncated):
    state_tensor = torch.tensor(observation, dtype=torch.float32)
    
    with torch.no_grad():
        
        action, _, _ = smart_brain.act(state_tensor)
  
    observation, reward, terminated, truncated, info = env.step(int(action))

env.close()