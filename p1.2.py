# Min–Max Composition of Two Fuzzy Relations (Simplified)

def input_relation(name):
    """Input a fuzzy relation matrix from the user."""
    while True:
        try:
            rows = int(input(f"Enter number of rows for {name}: "))
            cols = int(input(f"Enter number of columns for {name}: "))
            if rows > 0 and cols > 0:
                break
            else:
                print(" Rows and columns must be positive integers.")
        except ValueError:
            print("Please enter valid integers.")

    matrix = []
    print(f"\nEnter membership values for {name} (0 to 1):")
    for i in range(rows):
        row = []
        for j in range(cols):
            while True:
                try:
                    val = float(input(f"{name}[{i+1},{j+1}]: "))
                    if 0 <= val <= 1:
                        row.append(val)
                        break
                    else:
                        print(" Value must be between 0 and 1.")
                except ValueError:
                    print("⚠️ Enter a numeric value.")
        matrix.append(row)
    return matrix, rows, cols


def min_max_composition(R1, R2):
    """Compute Min–Max Composition of R1 and R2."""
    result = []
    for i in range(len(R1)):
        row = []
        for j in range(len(R2[0])):
            row.append(max(min(R1[i][k], R2[k][j]) for k in range(len(R1[0]))))
        result.append(row)
    return result


def display(matrix, name):
    print(f"\n{name}:")
    for row in matrix:
        print(" ".join(f"{v:.2f}" for v in row))


# --- Main Program ---
print("Fuzzy Relation Composition (Min–Max)")

# Input first relation
R1, r1_rows, r1_cols = input_relation("R1")

# Input second relation with size check
while True:
    R2, r2_rows, r2_cols = input_relation("R2")
    if r1_cols == r2_rows:
        break
    print("Columns of R1 must equal rows of R2. Re-enter R2.")

# Display matrices
display(R1, "R1")
display(R2, "R2")

# Compute composition
result = min_max_composition(R1, R2)
display(result, "R1 ∘ R2 (Min–Max Composition)")
