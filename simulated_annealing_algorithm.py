import random
import numpy as np
import matplotlib.pyplot as plt

def generate_random_coordinates(num_points, x_range=(20, 200), y_range=(20, 200)):
   coordinates = []
    
   for _ in range(num_points):
      x = random.randint(x_range[0], x_range[1])  # Generate random x between x_range
      y = random.randint(y_range[0], y_range[1])  # Generate random y between y_range
        
        # Introduce some clustering by occasionally reusing x values
      if random.random() > 0.7:  
         x = random.choice([20, 60, 100, 140, 180, 200])  # Common x-values from the example
            
      coordinates.append((x, y))
    
   return coordinates

def simulated_annealing():

   max_temperature = 10000 # start temperature
   temperature = max_temperature # current temperature
   stopping_temp = 1e-8 # end temperature
   cooling_rate = 0.991 #  cooling rate (0.991 for 30 points) (0.980 for 20 points)
   evolution_history = [] # array to store the best distance in each iteration
   temperature_history = []
   number_of_iterations = 0 # variable to track the number of iterations

   coordinates = generate_random_coordinates(30) # generate random coordinates
   candidate = create_solution(coordinates) # initialize the starting solution
   candidate_distance = calculate_distance(candidate) # calculate the distance of the starting solution

   best_distance = candidate_distance # initialize the best distance
   best_path = candidate # initialize the best path

   while temperature > stopping_temp: # loop until the temperature reaches the end temperature
      number_of_iterations += 1
      new_candidate = generate_neighbour(candidate) # generate a new candidate
      new_candidate_distance = calculate_distance(new_candidate) # calculate the distance of the new candidate
      distance_diff = new_candidate_distance - candidate_distance # calculate the difference in distance
      if distance_diff < 0: # if the new candidate is better than the current candidate update the candidate
         candidate = new_candidate 
         candidate_distance = new_candidate_distance
      else:
         prob = np.exp(-distance_diff / temperature) # calculate the probability of accepting the new candidate
         if random.uniform(0, 1) < prob: # accept the new candidate with a certain probability
            candidate = new_candidate
            candidate_distance = new_candidate_distance

      if candidate_distance < best_distance: # if the new candidate is better than the current best candidate update the best candidate
         best_distance = candidate_distance
         best_path = candidate

      temperature_history.append(temperature)
      evolution_history.append(best_distance) # store the best distance in the array
      temperature *= cooling_rate # decrease the temperature

   print(f"Iterations: {number_of_iterations}")
   return best_distance, best_path, evolution_history, temperature_history, coordinates
   

def create_solution(coordinates): # create a random solution
   path = coordinates.copy() # copy the coordinates
   random.shuffle(path) # shuffle the coordinates
   return path

def generate_neighbour(path): # generate a random neighbour
   i, j = sorted(random.sample(range(len(path)), 2)) # choose two points in the path to swap
   new_path = path[:i] + path[i:j+1][::-1] + path[j+1:] # swap the genes between the chosen points in the path in reverse order
   return new_path 

def fitness_function(path): # calculate the fitness of the path
   return 1 / calculate_distance(path)

def calculate_distance(path): # calculate the distance of the path
   distance = 0
   for i in range(len(path)): # loop through the path
      x1, y1 = path[i-1] # first coordinate
      x2, y2 = path[i] # second coordinate
      distance += np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2) # Euclidean distance

   return distance

def plot_best_path(coordinates, best_path): # plot the best path
   x_coords = [x for x, y in best_path] + [best_path[0][0]]
   y_coords = [y for x, y in best_path] + [best_path[0][1]]

   plt.figure(figsize=(10, 6))
   plt.plot(x_coords, y_coords, 'bo-', label="Route")

   for idx, (x, y) in enumerate(coordinates):
      plt.text(x, y, f'{idx}', fontsize=12, ha='right', va='bottom')
      plt.plot(x, y, 'ro')

   plt.title("Best Path")
   plt.xlabel("X coordinates")
   plt.ylabel("Y coordinates")
   plt.grid(True)
   plt.show()

def plot_evolution(evolution_history): # plot the best distance in each iteration
   plt.figure(figsize=(10, 6))
   plt.plot(evolution_history, 'g-', label='Best Distance Over Time')
   plt.title("Evolution of Best Distance in Simulated Annealing")
   plt.xlabel("Iteration")
   plt.ylabel("Best Distance")
   plt.grid(True)
   plt.legend()
   plt.show()

def plot_temperature_change(temperature_history): # plot the change in temperature
   plt.figure(figsize=(12, 6))
   plt.plot(temperature_history, 'r-', label='Temperature Over Time')
   plt.title("Change in Temperature During Simulated Annealing")
   plt.xlabel("Iteration")
   plt.ylabel("Temperature")
   plt.ylim(0, 10000)  # set y-limit to show the full range from 0 to max temperature
   plt.grid(True)
   plt.legend()
   plt.show()

def path_to_indices(path): # convert the path to indices
   return [coordinates.index(coordinate) for coordinate in path] # iterate through the coordinates

best_distance, best_path, evolution_history, temperature_history, coordinates = simulated_annealing() # run the genetic algorithm
print(f"Best path: {path_to_indices(best_path)}")
print(f"Best distance: {best_distance}")
plot_best_path(coordinates, best_path) # plot the best path
plot_evolution(evolution_history) # plot the best distance in each iteration
plot_temperature_change(temperature_history)