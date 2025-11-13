import numpy as np
import random
import pandas as pd
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# --- Load dataset ---
# Replace with your actual CSV file path
df = pd.read_csv("SCOA_A4.csv")

# Assuming columns: sepal_length, sepal_width, petal_length, petal_width, species
X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

# --- GA Setup ---
POP_SIZE = 20
N_GENERATIONS = 10
MUTATION_RATE = 0.2

# Chromosome: [max_depth, min_samples_split, min_samples_leaf, max_features]
def create_chromosome():
    return [
        random.randint(1, 20),      # max_depth
        random.randint(2, 10),      # min_samples_split
        random.randint(1, 5),       # min_samples_leaf
        random.randint(1, X.shape[1])  # max_features
    ]

def fitness(chromosome):
    max_depth, min_samples_split, min_samples_leaf, max_features = chromosome
    model = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features
    )
    scores = cross_val_score(model, X, y, cv=5)
    return scores.mean()

def selection(population, fitnesses):
    idx = np.argsort(fitnesses)[-2:]  # Select top 2
    return [population[idx[0]], population[idx[1]]]

def crossover(parent1, parent2):
    point = random.randint(1, len(parent1)-1)
    child1 = parent1[:point] + parent2[point:]
    child2 = parent2[:point] + parent1[point:]
    return child1, child2

def mutate(chromosome):
    if random.random() < MUTATION_RATE:
        chromosome[0] = random.randint(1, 20)
    if random.random() < MUTATION_RATE:
        chromosome[1] = random.randint(2, 10)
    if random.random() < MUTATION_RATE:
        chromosome[2] = random.randint(1, 5)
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

print("\n=== Best Hyperparameters Found ===")
print(f"Max Depth        : {best_chromo[0]}")
print(f"Min Samples Split: {best_chromo[1]}")
print(f"Min Samples Leaf : {best_chromo[2]}")
print(f"Max Features     : {best_chromo[3]}")
print(f"Best CV Accuracy : {fitnesses[best_idx]:.4f}")

# --- Final Evaluation ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

final_model = DecisionTreeClassifier(
    max_depth=best_chromo[0],
    min_samples_split=best_chromo[1],
    min_samples_leaf=best_chromo[2],
    max_features=best_chromo[3]
)
final_model.fit(X_train, y_train)

y_pred = final_model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("\n=== Final Model Evaluation ===")
print(f"Test Accuracy: {acc:.4f}")
print("\nConfusion Matrix:\n", cm)
print("\nClassification Report:\n", classification_report(y_test, y_pred))
