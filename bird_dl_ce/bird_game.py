import os
import time
import random
import sys
import tty
import termios
import select
import pyfiglet
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
import math

import numpy as np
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

fd = sys.stdin.fileno()
old_settings = termios.tcgetattr(fd)
tty.setcbreak(fd)

def get_key():
    key = None
    if select.select([sys.stdin], [], [], 0) == ([sys.stdin], [], []):
        key = sys.stdin.read(1)
    if key == 'q':
        exit(0)
    return key 

stats = {}

game_mt = [[0 for _ in range(MAX_W)] for _ in range(MAX_H)]
console = Console()
h, w = console.size

def pmt():
    wr = int(MAX_W/w)
    hr = int(MAX_H/h)
    prev_coords = [0, 0]
    print_mt = [[0 for _ in range(w)] for _ in range(h)]
    rows = []
    for i in range(h-1):
        row = ''
        if i == 1:
            row = str(stats)
            row += ' ' * (w - len(row))
            rows.append(row)
        for j in range(w):
            coords = [wr*j, hr*i]
            if coords == prev_coords:
                continue
            prev_coords = coords
            pixel = game_mt[coords[1]][coords[0]]
            if pixel == 0:
                #print(' ', end='')
                #console.print(' ', end='')
                #print_mt[coords[1]][coords[0]] = ' '
                row += ' '
            elif pixel == 1:
                #print('|', end='')
                #console.print('|', end='')
                #print_mt[coords[1]][coords[0]] = '|'
                row += '|'
                game_mt[coords[1]][coords[0]] = 0 #flash
            elif pixel == 2:
                #print('#', end='')
                #console.print('#', end='')
                #print_mt[coords[1]][coords[0]] = '#'
                row += 'v'
                game_mt[coords[1]][coords[0]] = 0 #flash
            elif pixel == 3:
                row += '>'
                game_mt[coords[1]][coords[0]] = 0 #flash
            elif pixel == 4:
                row += '-'
                game_mt[coords[1]][coords[0]] = 0 #flash
            else:
                row += '='
                game_mt[coords[1]][coords[0]] = 0 #flash
        #print()
        if i != 0:
            rows.append(row)
    console.print('\n'.join(rows))

class Pipe:
    def __init__(self):
        self.y = random.randrange(0, MAX_H - GAP)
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
        #self.v = v
    def destroy(self):
        print(frame)
        print(pyfiglet.figlet_format(str(score), font="colossal"))
        if score in stats:
            stats[score] += 1
        else:
            stats[score] = 1
        #exit(0)
        reset()
        #input()
        return 0

frame = 0
bird = Bird()
pipes = []

def reset():
    global bird
    global pipes
    global start
    global score
    frame = 0
    bird = Bird()
    pipes = []
    start = False
    score = 0

def update():
    #global frame
    global score
    bird.y -= bird.v
    bird.v -= G

    # not tested
    if bird.y > MAX_H:
        bird.destroy()
        return 0
    elif bird.y < 0:
        bird.y = 0

    deleted = 0
    for i in range(len(pipes)):
        #if bird.y > MAX_H:
        #    bird.destroy()
        #    return 0
        #elif bird.y < 0:
        #    bird.y = 0
        pipes[i-deleted].x -= 1 #SPEED previously
        if (bird.x == pipes[i-deleted].x):
            if pipes[i-deleted].y <= bird.y and bird.y <= pipes[i-deleted].y + GAP:
                score += 1
            else:
                bird.destroy()
                return 0
        if pipes[i-deleted].x <= 0:
            del pipes[i-deleted]
            deleted += 1
    if frame % PIPE_TIMEOUT == 0:
        pipe = Pipe()
        pipes.append(pipe)

def info():
    print(f"Bird: x{bird.x}, y{bird.y}, v{bird.v}\n")
    for i in range(len(pipes)):
        print(f"Pipe #{i}: s{pipes[i].y}, x{pipes[i].x}\n")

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

model = CEModel()
model.load_state_dict(torch.load('bird_best_186_8z.pth'))
#model.load_state_dict(torch.load('bird_weights.pth'))
model.eval()


while (1):
    #start = False #idk why it was needed to start later
    start = True
    while (1):
        w = os.get_terminal_size().columns
        h = os.get_terminal_size().lines
    
        update()
        #info()
    
        frame += 1
        if start == False and frame >= 150:
            frame = 0
            start = True

        if len(pipes) > 0:
            state = torch.tensor((pipes[0].x, pipes[0].y, bird.y, bird.v, G, GAP), dtype=torch.float32)
        else:
            state = torch.tensor((MAX_W, MAX_H/2, bird.y, bird.v, G, GAP), dtype=torch.float32)
        
        if len(pipes) > 0:
            state = torch.tensor((pipes[0].x, pipes[0].y, bird.y, bird.v, G, GAP), dtype=torch.float32)
        else:
            state = torch.tensor((MAX_W, MAX_H/2, bird.y, bird.v, G, GAP), dtype=torch.float32)

        logits = model(state)
        probs = torch.softmax(logits, dim=-1).tolist()
        action = random.choices([0,1], weights=probs, k=1)[0] # randomness
        #action = torch.argmax(logits).item() # determinism

    
        if action == 1:
            bird.fly()
        #elif key == " ":
        #    dash = True
        #    bird.dash()
        dash = False
    
        if start:
            bird_screen(dash)
            pmt()
            time.sleep(1/SPEED)
        else:
            bird.y = MAX_H/2
            bird.v = 0
