import random
import numpy as np
import matplotlib.pyplot as plt

'''coordinates = [(60, 200), (180, 200), (100, 180), (140, 180), (20, 160), 
          (80, 160), (200, 160), (140, 140), (40, 120), (120, 120),
          (180, 100), (60, 80), (100, 80), (180, 60), (20, 40), 
          (100, 40), (200, 40), (20, 20), (60, 20), (160, 20)]'''

coordinates = [(70, 190), (170, 190), (110, 180), (150, 180), (30, 160),
(90, 160), (210, 150), (130, 140), (50, 130), (110, 120),
(180, 110), (60, 90), (100, 90), (170, 60), (20, 50),
(90, 50), (210, 40), (20, 30), (70, 30), (150, 20),
(60, 210), (180, 210), (100, 170), (140, 170), (20, 170),
(80, 150), (200, 170), (140, 150), (40, 110), (120, 110)]

def genetic_algorithm(number_of_generation=800, number_of_population=60):
   population = create_population(number_of_population) # initialize the starting population

   best_distance = float('inf')
   best_path = None
   change_rate = 0.05 # variable to change the rate of the mutation and crossover
   no_improvement_generations = 0 # variable to track the number of generations without improvement
   previous_best_distance = 0 # variable to track the best distance in the previous generation

   evolution_history = [] # array to store the best distance in each generation

   for i in range(number_of_generation):
      population = sorted(population, key=lambda path: calculate_distance(path)) # sort by distance
      new_population = population[:int(number_of_population * 0.2)] # select top 20% of the population and keep them for the next generation (Elitism Selection)
      fitness_sum = sum(fitness(path) for path in population) # calculate the total fitness of the population

      while len(new_population) < number_of_population:
         #parent1 = tournament_selection(population) # select two parents from the population
         #parent2 = tournament_selection(population)
         parent1 = rulet_selection(population, fitness_sum)
         parent2 = rulet_selection(population, fitness_sum)

         child1 = crossover_function(parent1, parent2, change_rate) # create two children from the parents and change the genes in the child
         child2 = crossover_function(parent2, parent1, change_rate)

         mutation_function(child1, change_rate) # change the genes in the children by mutation
         mutation_function(child2, change_rate)

         new_population.extend([child1, child2]) # add the children to the new population

      best_path = min(new_population, key=calculate_distance) # select the best path in the new population
      print(f"Generation {i}: Best distance = {calculate_distance(best_path)} Best path = {path_to_indices(best_path)}")
      evolution_history.append(calculate_distance(best_path))

      if i % 20 == 0: # create new individuals every 20 generations to keep diversity
         new_individuals = create_population(int(number_of_population * 0.1))
         new_population.extend(new_individuals)

      if best_distance == previous_best_distance: # iterate generation without improvement
         no_improvement_generations += 1
      else:
         no_improvement_generations = 0

      if no_improvement_generations > 5: # increase the change rate after 5 generations without improvement
         change_rate = 0.3
      else:
         change_rate = 0.05

      previous_best_distance = calculate_distance(best_path) # update the best distance

      population = new_population # update the population with the new generation
        
   return evolution_history[-1], best_path, evolution_history

def create_population(number_of_population):
   Population = [] # list of paths

   for _ in range(number_of_population): 
      path = random.sample(coordinates, len(coordinates))  # list of coordinates
      Population.append(path)

   return Population

def calculate_distance(path):
   distance = 0
   for i in range(len(path)):
      x1, y1 = path[i-1] # previous coordinate
      x2, y2 = path[i] # current coordinate
      distance += np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2) # Euclidean distance ()
   return distance

def fitness(path):
   return 1 / (calculate_distance(path) + 1e-6) # reverse of the distance to make it more suitable for optimization (1e-6 to avoid division by zero)

def rulet_selection(population, fitness_sum):
   random_num = random.uniform(0, fitness_sum) # random number between 0 and the sum of the fitness
   pop_fitness = 0
   for path in population: # add the fitness of each path until the random number is reached
      pop_fitness += fitness(path)
      if pop_fitness > random_num:
         return path

def tournament_selection(population, tournament_pool_size=5):
   tournament = random.sample(population, tournament_pool_size) # choose random paths from the population for the tournament pool
   tournament_fitness = [fitness(path) for path in tournament] # list of fitness of the random paths
   total_fitness = sum(tournament_fitness) 
    
   selection_probs = [f / total_fitness for f in tournament_fitness] # probability of choosing each path from the pool based on its fitness
   return random.choices(tournament, weights=selection_probs, k=1)[0] # choose a path based on the probabilities 

def crossover_function(parent1, parent2, crossover_rate):
   if crossover_rate < 0.6:
      point = random.randint(0, len(parent1) - 1) # choose a crossover point in gap between 0 and the length of the parent
      child = parent1[:point] + [p for p in parent2 if p not in parent1[:point]] # add the genes between the chosen point and the end of the parent
   else:
      i, j = sorted(random.sample(range(len(parent1)), 2)) # choose two points in the parent to swap
      child = [None] * len(parent1)
      child[i:j+1] = parent1[i:j+1] # swap the genes between the chosen points in the parent
        
      pos = j + 1
      for p in parent2: # add the remaining genes from the second parent to the child 
         if p not in child:
            if pos >= len(parent1):
               pos = 0
            child[pos] = p
            pos += 1

   return child

def mutation_function(path, mutation_rate):
   if mutation_rate < 0.1:
      mutation_type = random.choice(['swap', 'invert'])
   else:
      mutation_type = random.choice(['swap', 'invert', 'shuffle'])

   if mutation_type == 'swap':
      i, j = random.sample(range(len(path)), 2)
      path[i], path[j] = path[j], path[i]

   elif mutation_type == 'invert':
      i, j = sorted(random.sample(range(len(path)), 2))
      path[i:j] = path[i:j][::-1]

   elif mutation_type == 'shuffle':
      i, j = sorted(random.sample(range(len(path)), 2)) # choose two points in the parent to swap
      sub_path = path[i:j] # save the genes between the chosen points
      random.shuffle(sub_path) # shuffle the genes
      path[i:j] = sub_path # change the genes to the shuffled ones

   return path

def plot_best_path(coordinates, best_path):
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

def plot_evolution(evolution_history):
   plt.figure(figsize=(10, 6))
   plt.plot(evolution_history, 'g-', label='Best Distance Over Time')
   plt.title("Evolution of Best Distance in Genetic Algorithm")
   plt.xlabel("Generation")
   plt.ylabel("Best Distance")
   plt.grid(True)
   plt.legend()
   plt.show()

def path_to_indices(path): # convert the path to indices
   return [coordinates.index(coordinate) for coordinate in path]

best_distance, best_path, evolution_history = genetic_algorithm()
print(f"Best path: {path_to_indices(best_path)}")
print(f"Best distance: {best_distance}")
plot_best_path(coordinates, best_path)
plot_evolution(evolution_history)
