import numpy as np
import random
import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder, StandardScaler


df = pd.read_csv("SCOA_A4.csv")

print("Dataset loaded successfully!")
print(df.head(), "\n")

# --- Preprocessing ---
# Separate features and target column
# 👇 update 'target_column_name' to your actual label column
X = df.drop(columns=["species"])
y = df["species"]

# Encode categorical target if needed
if y.dtype == 'object':
    y = LabelEncoder().fit_transform(y)

# Scale numeric features
X = StandardScaler().fit_transform(X)

# --- GA Setup ---
POP_SIZE = 20
N_GENERATIONS = 10
MUTATION_RATE = 0.2

# Chromosome: [C, kernel_index, gamma_index]
kernel_options = ['linear', 'poly', 'rbf', 'sigmoid']
gamma_options = ['scale', 'auto']

def create_chromosome():
    return [
        round(random.uniform(0.1, 10), 2),
        random.randint(0, len(kernel_options)-1),
        random.randint(0, len(gamma_options)-1)
    ]

def fitness(chromosome):
    C, kernel_idx, gamma_idx = chromosome
    kernel = kernel_options[kernel_idx]
    gamma = gamma_options[gamma_idx]
    
    model = SVC(C=C, kernel=kernel, gamma=gamma)
    scores = cross_val_score(model, X, y, cv=5)
    return scores.mean()

def selection(population, fitnesses):
    idx = np.argsort(fitnesses)[-2:]  # top 2
    return [population[idx[0]], population[idx[1]]]

def crossover(parent1, parent2):
    point = random.randint(1, len(parent1)-1)
    child1 = parent1[:point] + parent2[point:]
    child2 = parent2[:point] + parent1[point:]
    return child1, child2

def mutate(chromosome):
    if random.random() < MUTATION_RATE:
        chromosome[0] = round(random.uniform(0.1, 10), 2)
    if random.random() < MUTATION_RATE:
        chromosome[1] = random.randint(0, len(kernel_options)-1)
    if random.random() < MUTATION_RATE:
        chromosome[2] = random.randint(0, len(gamma_options)-1)
    return chromosome

# --- Run GA ---
population = [create_chromosome() for _ in range(POP_SIZE)]

for gen in range(N_GENERATIONS):
    fitnesses = [fitness(chromo) for chromo in population]
    print(f"Generation {gen} - Best Fitness: {max(fitnesses):.4f}")

    new_population = []
    parents = selection(population, fitnesses)
    for _ in range(POP_SIZE // 2):
        child1, child2 = crossover(parents[0], parents[1])
        new_population.append(mutate(child1))
        new_population.append(mutate(child2))

    population = new_population

# --- Best Result ---
fitnesses = [fitness(chromo) for chromo in population]
best_idx = np.argmax(fitnesses)
best_chromo = population[best_idx]

print("\nBest Hyperparameters (SVM):")
print(f"C: {best_chromo[0]}")
print(f"Kernel: {kernel_options[best_chromo[1]]}")
print(f"Gamma: {gamma_options[best_chromo[2]]}")
print("Best Accuracy:", fitnesses[best_idx])
