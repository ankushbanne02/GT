import numpy as np
import random
import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestClassifier  
from sklearn.preprocessing import LabelEncoder, StandardScaler


df = pd.read_csv("SCOA_A4.csv")

print(" Dataset loaded successfully!\n")
print(df.head(), "\n")


X = df.drop(columns=["species"])
y = df["species"]


if y.dtype == 'object':
    y = LabelEncoder().fit_transform(y)


X = StandardScaler().fit_transform(X)

POP_SIZE = 20
N_GENERATIONS = 10
MUTATION_RATE = 0.2

def create_chromosome():
    return [
        random.randint(10, 200),     # n_estimators
        random.randint(1, 20),       # max_depth
        random.randint(2, 10),       # min_samples_split
        random.randint(1, X.shape[1])  # max_features
    ]

def fitness(chromosome):
    n_estimators, max_depth, min_samples_split, max_features = chromosome
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        max_features=max_features,
        random_state=42
    )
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
        chromosome[0] = random.randint(10, 200)
    if random.random() < MUTATION_RATE:
        chromosome[1] = random.randint(1, 20)
    if random.random() < MUTATION_RATE:
        chromosome[2] = random.randint(2, 10)
    if random.random() < MUTATION_RATE:
        chromosome[3] = random.randint(1, X.shape[1])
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

print("\n Best Hyperparameters (Random Forest):")
print(f"Number of Estimators: {best_chromo[0]}")
print(f"Max Depth: {best_chromo[1]}")
print(f"Min Samples Split: {best_chromo[2]}")
print(f"Max Features: {best_chromo[3]}")
print("Best Accuracy:", fitnesses[best_idx])
