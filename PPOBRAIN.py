from torch import nn
import torch
from torch.distributions import Normal, Categorical
 
class PPOModule(nn.Module):
    def __init__(self, statedim, actiondim) -> None:
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(statedim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, actiondim),
            nn.Softmax(dim=-1)
        )
        self.critic = nn.Sequential(
            nn.Linear(statedim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

    def act(self, x):
        action_probs = self.actor(x)
        dist = Categorical(action_probs)
        action = dist.sample()
        action_logprob = dist.log_prob(action)
        state_value = self.critic(x)
        return action.numpy(), action_logprob, state_value


class PPOModuleContinous(nn.Module):
    def __init__(self, statedim, actiondim) -> None:
        super().__init__()
        
        self.actor = nn.Sequential(
            nn.Linear(statedim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
        )
         
        self.mu_head = nn.Linear(64, actiondim)
        self.log_std = nn.Parameter(torch.zeros(1, actiondim))
         
        self.critic = nn.Sequential(
            nn.Linear(statedim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

    def act(self, x):
        
        features = self.actor(x) 
        mu = self.mu_head(features)
        std = torch.exp(self.log_std)

        dist = Normal(mu, std)
        action = dist.sample()
 
        log_prob = dist.log_prob(action).sum(axis=-1)
        state_value = self.critic(x)
        
        return action.numpy(), log_prob, state_value

    def get_action_params(self, x):
      
        features = self.actor(x)
        mu = self.mu_head(features)
        return mu, self.log_std