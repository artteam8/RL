from maze import *
import random
import pyfiglet
import numpy as np

# Initialize the agent
agent = Player(0, 0)

# Define the end point
end_x, end_y = cols - 1, rows - 1  # Bottom-right corner

n = 10
q = 0.8
actions = ['up', 'right', 'down', 'left']
n_actions = len(actions)
known_probs = {}
steps = 0
prev_steps = -1


for iteration in range(100):
    trajectories = []

    stop = 0
    if steps == prev_steps: # then (probably) the path is the same
        stop = 1
        print("The probs", known_probs)
        print("Iteration", str(iteration))
        input("Showing the run, press ENTER")
    prev_steps = steps


    for run in range(n):
        # Main game loop
        running = True
        trajectory = {'states': [], 'actions': [], 'rewards': []}

        steps = 0
    
        while running:
            cur_state = (agent.x, agent.y)
            probs = known_probs[cur_state] if (cur_state in known_probs) else np.array([1/n_actions for _ in range(n_actions)])
            action = random.choices(actions, weights=probs, k=1)[0]
            print(steps)
            steps += 1
    
            agent.move(action)
    
            trajectory['states'].append(cur_state)
            trajectory['actions'].append(action)
            trajectory['rewards'].append(-1)
    
        
            # Check if the agent has reached the end point
            if agent.x == end_x and agent.y == end_y:
                #print("Agent has reached the end point! Reward given.")
                print(pyfiglet.figlet_format("GOAL!!!", font="colossal"))
                running = False  # End the game
                trajectories.append(trajectory)
                agent.x = 0
                agent.y = 0
                #input()
        
            # Draw the maze
            screen.fill(GREY)
            for row in grid:
                for cell in row:
                    cell.draw()
        
            # Draw the start point (top-left corner)
            pygame.draw.rect(screen, RED, (0, 0, cell_size, cell_size))  # Start point
        
            # Draw the end point (bottom-right corner)
            pygame.draw.rect(screen, GREEN, ((cols - 1) * cell_size, (rows - 1) * cell_size, cell_size, cell_size))  # End point
        
            agent.draw()
        
            pygame.display.flip()
            if not stop:
                pygame.time.delay(2)  # Adjust the speed of agent movement
            else:
                pygame.time.delay(100) # slowed for final run
        if stop: # if stop, show the final run and quit
            break

    if stop:
        break

    print("="*200)


    all_rewards = [sum(tr['rewards']) for tr in trajectories]
    gamma_q = np.quantile(all_rewards, q)
    elite_traj = [tr for tr in trajectories if sum(tr['rewards']) >= gamma_q]

    known_states = set()
    for trajectory in trajectories:
        known_states.update(trajectory['states'])

    known_probs = {state: np.array([0 for _ in range(n_actions)]) for state in known_states}
    num_of_state = {state: 0 for state in known_states}

    for trajectory in elite_traj:
        for i in range(len(trajectory['states'])):
            state = trajectory['states'][i]
            num_of_state[state] += 1
            action = trajectory['actions'][i]

            table = {'up': 0, 'right': 1, 'down': 2, 'left': 3}
            known_probs[state][table[action]] += 1

    known_probs = {state: probs/num_of_state[state] for state, probs in known_probs.items()}
    print(known_probs)


pygame.quit()


