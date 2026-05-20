import gymnasium as gym
import torch
from torch import nn
from torch.distributions import Categorical
import torch.optim as optim
from PPOBRAIN import PPOModule



def update_ppo(network, optimizer, old_states, old_actions, old_logprobs, advantages, returns):
  new_prob = network.actor(old_states)
  dist = Categorical(new_prob)

  new_log_prob = dist.log_prob(old_actions)

  state_values = network.critic(old_states).squeeze()

  ratios = torch.exp(new_log_prob-old_logprobs)

  surr1 = ratios * advantages


  surr2 = torch.clamp(ratios,0.8,1.2) * advantages

  actor_loss = -torch.min(surr1,surr2).mean()

  critic_loss = nn.MSELoss()(state_values, returns)
  entropy = dist.entropy().mean()

  loss = actor_loss + 0.5*critic_loss - .01*entropy


  
  optimizer.zero_grad()
  loss.backward()
  optimizer.step()







envs = gym.make_vec("LunarLander-v3", num_envs=16)

brain = PPOModule(8, 4)

saved_weights = torch.load('smart_lunar_lander.pth')
brain.load_state_dict(saved_weights)


optimizer = optim.Adam(brain.parameters(), lr=0.0003)

observations, infos = envs.reset(seed=42)

for update in range(10000):
    
    states_notebook = []
    actions_notebook = []
    logprobs_notebook = []
    values_notebook = []
    rewards_notebook = []
    dones_notebook = [] 
    
    for step in range(128):
        
        state_tensor = torch.tensor(observations, dtype=torch.float32)
        
        actions, logprobs, values = brain.act(state_tensor)
        
        next_observations, rewards, terminations, truncations, infos = envs.step(actions)
        
        dones = terminations | truncations
        
        states_notebook.append(state_tensor)
        actions_notebook.append(torch.tensor(actions, dtype=torch.float32))
        logprobs_notebook.append(logprobs)
        values_notebook.append(values)
        rewards_notebook.append(torch.tensor(rewards, dtype=torch.float32))
        dones_notebook.append(torch.tensor(dones, dtype=torch.float32))
        
        observations = next_observations
 
    with torch.no_grad():
        next_state_tensor = torch.tensor(observations, dtype=torch.float32)
        next_value = brain.critic(next_state_tensor).squeeze()

    returns_list = []
    discounted_sum = next_value 
    
    for r, d in zip(reversed(rewards_notebook), reversed(dones_notebook)):
         
        discounted_sum = r + (0.99 * discounted_sum * (1.0 - d))
        returns_list.insert(0, discounted_sum)
         
    old_states = torch.stack(states_notebook).view(-1, 8)
    old_actions = torch.stack(actions_notebook).view(-1)
    old_logprobs = torch.stack(logprobs_notebook).view(-1).detach()
    
    returns_tensor = torch.stack(returns_list).view(-1)
    values_tensor = torch.stack(values_notebook).view(-1).detach()
    
    advantages = returns_tensor - values_tensor
    adv_mean = advantages.mean()
    adv_std = advantages.std()
    advantages = (advantages - adv_mean) / (adv_std + 1e-8)
    
    update_ppo(brain, optimizer, old_states, old_actions, old_logprobs, advantages, returns_tensor)
    
    avg_score = sum(rewards_notebook).mean().item()
    print(f"Update {update} | Average Frame Score: {avg_score:.2f}")

envs.close()
torch.save(brain.state_dict(), "smart_lunar_lander.pth")
print("Brain saved successfully!")