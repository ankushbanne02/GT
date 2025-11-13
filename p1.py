# Fuzzy Set Operations: Union, Intersection, Complement

def input_fuzzy_set(name):
    n = int(input(f"\nEnter number of elements in fuzzy set {name}: "))
    fuzzy_set = {}
    for i in range(n):
        x = input(f"Enter element {i+1}: ")
        mu = float(input(f"Enter membership value of {x} (0 to 1): "))
        fuzzy_set[x] = mu
    return fuzzy_set


def union(A, B):
    result = {}
    for x in A:
        result[x] = max(A[x], B[x])
    return result


def intersection(A, B):
    result = {}
    for x in A:
        result[x] = min(A[x], B[x])
    return result


def complement(A):
    result = {}
    for x in A:
        result[x] = 1 - A[x]
    return result


# --- Main Program ---
print("Fuzzy Set Operations")
print("---------------------")

# Input sets
A = input_fuzzy_set("A")
B = input_fuzzy_set("B")

if len(A) != len(B):
    print("Error: Fuzzy sets A and B must have the same number of elements.")
    exit(1)

# Perform operations
union_result = union(A, B)
intersection_result = intersection(A, B)
complement_A = complement(A)
complement_B = complement(B)

# Display results
print("\nFuzzy Set A:", A)
print("Fuzzy Set B:", B)
print("\nUnion (A ∪ B):", union_result)
print("Intersection (A ∩ B):", intersection_result)
print("Complement of A (Ā):", complement_A)
print("Complement of B (B̄):", complement_B)
