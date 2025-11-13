# Fuzzy Relation Operations: Input + Cartesian Product

def input_fuzzy_relation(name):
    """
    Takes fuzzy relation input safely from the user.
    Handles non-numeric and out-of-range membership values.
    """
    while True:
        try:
            n = int(input(f"\nEnter number of elements in fuzzy relation {name}: "))
            if n <= 0:
                print(" Number of elements must be positive.")
                continue
            break
        except ValueError:
            print("⚠️ Please enter a valid integer number.")

    relation = {}
    for i in range(n):
        x = input(f"Enter element {i+1} of {name}: ")

        # Validate numeric input for membership
        while True:
            try:
                mu = float(input(f"Enter membership value of {x} (0 to 1): "))
                if 0 <= mu <= 1:
                    break
                else:
                    print(" Membership value must be between 0 and 1.")
            except ValueError:
                print(" Please enter a numeric value between 0 and 1.")

        relation[x] = mu

    return relation



def cartesian_product(A, B):
    
    result = {}
    for x in A:
        for y in B:
            result[(x, y)] = min(A[x], B[y])
    return result


# --- Main Program ---
print("Fuzzy Relation Operations")
print("--------------------------")

# Input fuzzy relations
A = input_fuzzy_relation("A")
B = input_fuzzy_relation("B")

# Display inputs
print("\nFuzzy Relation A:", A)
print("Fuzzy Relation B:", B)

# Perform Cartesian product
cartesian_result = cartesian_product(A, B)

# Display Cartesian Product
print("\nCartesian Product (A × B):")
print("---------------------------")
for pair, value in cartesian_result.items():
    print(f"{pair}: {value:.2f}")
