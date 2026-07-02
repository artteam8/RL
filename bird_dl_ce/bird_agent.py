import os
import time
import random
import math
import pyfiglet

#import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FLYING_FORCE = 3.2
G = 1/12
GAP = 7
SPEED = 100
MAX_W = 227
MAX_H = 59
PIPE_TIMEOUT = 100
def floor(x):
    return math.floor(x * 100) / 100
FLY_SPEED = G * 12
score = 0

game_mt = [[0 for _ in range(MAX_W)] for _ in range(MAX_H)]

class Pipe:
    def __init__(self):
        self.y = random.randrange(1, MAX_H - GAP)
        self.x = MAX_W-10

class Bird:
    def __init__(self):
        self.x = int(MAX_W*0.1)
        self.y = MAX_H/2
        self.v = 0
        self.fly()
    def fly(self):
        self.v = FLY_SPEED
    def dash(self):
        global frame
        global game_mt
        x = self.x
        y = self.y
        v = self.v
        self.v = 0
        for i in range(20):
            game_mt[int(self.y)][int(self.x) + i] = 5
            frame += 1
            update()
            self.v = 0
            self.x = x
            self.y = y
    def destroy(self):
        print(frame)
        reset()


def reset():
    global frame
    global bird
    global pipes
    global start
    global score
    frame = 0
    bird = Bird()
    pipes = []
    start = True
    score = 0

def update():
    global score
    bird.y -= bird.v
    bird.v -= G

    if bird.y > MAX_H:
        #bird.destroy()
        return -1
    elif bird.y < 0:
        bird.y = 0

    if frame % PIPE_TIMEOUT == 0:
        pipe = Pipe()
        pipes.append(pipe)

    deleted = 0
    for i in range(len(pipes)):
        pipes[i-deleted].x -= 1 #SPEED previously
        if (bird.x == pipes[i-deleted].x):
            if pipes[i-deleted].y <= bird.y and bird.y <= pipes[i-deleted].y + GAP:
                score += 1
                return 1 + abs(pipes[i-deleted].y / (MAX_H/2) - 1) - abs((bird.y - (pipes[i-deleted].y + (GAP/2))) / (GAP))
                #          increase for pipes on edges (<=1)         decrease for flying far from center (<=0.5)
            else:
                #bird.destroy()
                return -1
        if pipes[i-deleted].x <= 0:
            del pipes[i-deleted]
            deleted += 1
    return 0

def info():
    print(f"Bird: x{bird.x}, y{bird.y}, v{bird.v}\n")
    for i in range(len(pipes)):
        print(f"Pipe #{i}: s{pipes[i].y}, x{pipes[i].x}\n")
    print(frame)

def bird_screen(dash):
    game_mt[int(bird.y)][int(bird.x)] = 2
    game_mt[int(bird.y)][int(bird.x + 20)] = 3 #dash projection
    if not dash:
        for i in range(10, 20):
            game_mt[int(bird.y)][int(bird.x + i)] = 4 #dash line projection
    else:
        for i in range(1, 20):
            game_mt[int(bird.y)][int(bird.x + i)] = 5 #dash trail
    for pipe in pipes:
        for i in range(MAX_H):
            if not ((pipe.y <= i) and (i <= pipe.y+GAP)):
                game_mt[i][int(pipe.x)] = 1

class CEModel(nn.Module):
    def __init__(self, hidden_dim=64):
        super().__init__()
        self.fc1 = nn.Linear(6, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 2)
    def forward(self, x):
        x = torch.tanh(self.fc1(x))
        x = self.fc2(x)
        return x

# custom quantile; minimal value from the list that is strictly greater than Q% others
def strict_quantile(data, q):
    sorted_data = sorted(data)
    n = len(sorted_data)
    if q == 0:
        return sorted_data[0]
    l = q * n

    for i in range(1, len(data)):
        if sorted_data[i] != sorted_data[i-1] and i >= l:
            return sorted_data[i]
    return None

w = os.get_terminal_size().columns
h = os.get_terminal_size().lines

frame = 0
bird = Bird()
pipes = []

hidden_dim = 16
model = CEModel(hidden_dim)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
actions = [0, 1] # do_nothing / fly
iters = 200
n = 100
q = 0.9
min_zero_scores = n

# important hyperparameter; 
# if bird doesn't fly at all, it falls on frame 26, earning 26 points for living
# if no penalty for flying, the bird will fly to the ceiling and crash into a pipe;
# if penalty is 26, bird doesn't get reward for living, and, obviously, doesn't want to live :(
# we should encourage it to fly just enough to stay in air. 24 is good
FLY_PENALTY = 24

start_iter = 0
#model.load_state_dict(torch.load('bird_checkpoint_70.pth'))
#start_iter = 71

for iteration in range(start_iter, iters):
    print(pyfiglet.figlet_format(str(iteration), font="colossal"))
    #start = False
    start = True
    trajectories = []
    scores = {}

    if iteration == 90:
        #FLY_PENALTY /= 2
        FLY_PENALTY = 0
        q = 0.7

    for run in range(n):
        reset()
        trajectory = {'states': [], 'actions': [], 'reward': 0}

        penalty = 0
        reward = 0

        while (value := update()) != -1: # -1=dead, 0=nothing, else=reward_for_pipe
            #info()
        
            frame += 1
            if start == False and frame >= 150:
                frame = 0
                start = True
        
            if len(pipes) > 0:
                state = torch.tensor((pipes[0].x, pipes[0].y, bird.y, bird.v, G, GAP), dtype=torch.float32)
            else:
                state = torch.tensor((MAX_W, MAX_H/2, bird.y, bird.v, G, GAP), dtype=torch.float32)
    
            logits = model(state)
            #temperature = max(0.3, 1.0 - iteration * 0.01)
            #logits = model(state) / temperature

            probs = torch.softmax(logits, dim=-1).tolist()
            action = random.choices(actions, weights=probs, k=1)[0]

            """
            if (iteration > 30):
                if bird.y > MAX_H/2:
                    penalty += (bird.y - MAX_H/2)**3 / 1000
            """
            if (iteration > 30):
                if bird.y > 0.8*MAX_H:
                    penalty += 3


            if value != 0:
                reward += value * 50
    
            if action == 1:
                bird.fly()
                penalty += FLY_PENALTY
            #elif action == 2:
            #    dash = True
            #    bird.dash()

            trajectory['states'].append(state)
            trajectory['actions'].append(action)

    
        if iteration < 90:
            trajectory['reward'] = reward + frame - penalty
        else:
            trajectory['reward'] = reward - penalty

        if score in scores:
            scores[score] += 1
        else:
            scores[score] = 1

        trajectories.append(trajectory)
    


    all_rewards = [tr['reward'] for tr in trajectories]
    #gamma_q = np.quantile(all_rewards, q) # bad if many equal low values
    gamma_q = strict_quantile(all_rewards, q)
    if gamma_q is None: # if all values were equal, better to skip (equal to random)
        continue
    elite_traj = [tr for tr in trajectories if tr['reward'] >= gamma_q]

    print(gamma_q)
    print(len(elite_traj))
    print(scores, scores[0], min_zero_scores)

    if scores[0] <= min_zero_scores:
        best = model.state_dict()
        min_zero_scores = scores[0]
        checkpoint_iteration = iteration

    states_list = []
    actions_list = []
    for traj in elite_traj:
        for s, a in zip(traj['states'], traj['actions']):
            states_list.append(s)
            actions_list.append(a)
    
    states_tensor = torch.stack(states_list)
    actions_tensor = torch.tensor(actions_list)

    
    dataset = torch.utils.data.TensorDataset(states_tensor, actions_tensor)
    loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)

    for epoch in range(10):
        for batch_states, batch_actions in loader:
            logits = model(batch_states)
            loss = F.cross_entropy(logits, batch_actions)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

torch.save(best, f'bird_{hidden_dim}_best_{checkpoint_iteration}_{min_zero_scores}z.pth')
torch.save(model.state_dict(), 'bird_weights.pth') # last
