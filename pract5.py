import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import matplotlib.pyplot as plt

# Step 1: Load stock data from CSV
csv_file = 'SCOA_ANN_expanded.csv'  # Replace with your CSV file path
df = pd.read_csv(csv_file)

# Step 2: Create target column (1 if next day's close is higher, else 0)
df['Target'] = np.where(df['Close'].shift(-1) > df['Close'], 1, 0)
df = df.dropna()  # Drop last row which has no target

# Step 3: Feature selection and scaling
features = df[['Open', 'High', 'Low', 'Close', 'Volume']]
scaler = MinMaxScaler()
X = scaler.fit_transform(features)
y = df['Target'].values

# Step 4: Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# Step 5: Build ANN model
model = Sequential()
model.add(Dense(64, input_dim=5, activation='relu'))
model.add(Dense(32, activation='relu'))
model.add(Dense(1, activation='sigmoid'))

model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
model.fit(X_train, y_train, epochs=50, batch_size=32, verbose=1)

# Step 6: Evaluate model
y_pred = (model.predict(X_test) > 0.5).astype("int32")
accuracy = accuracy_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)

print(f"\nAccuracy: {accuracy:.2f}")
print("Confusion Matrix:")
print(conf_matrix)

# Step 7: Plot actual vs predicted
plt.figure(figsize=(12,6))
plt.plot(y_test, label='Actual Movement', marker='o')
plt.plot(y_pred, label='Predicted Movement', marker='x')
plt.title("Stock Movement Prediction")
plt.xlabel("Days")
plt.ylabel("Movement (1=Up, 0=Down)")
plt.legend()
plt.show()

# Step 8: Predict for custom input
while True:
    print("\nEnter stock values to predict (or 'exit' to quit):")
    try:
        open_price = input("Open: ")
        if open_price.lower() == 'exit':
            break
        high_price = float(input("High: "))
        low_price = float(input("Low: "))
        close_price = float(input("Close: "))
        volume = float(input("Volume: "))

        # Scale input
        user_input = np.array([[float(open_price), high_price, low_price, close_price, volume]])
        user_input_scaled = scaler.transform(user_input)

        # Predict
        prediction = (model.predict(user_input_scaled) > 0.5).astype("int32")[0][0]
        if prediction == 1:
            print("Prediction: Stock will go UP tomorrow ")
        else:
            print("Prediction: Stock will go DOWN tomorrow ")

    except ValueError:
        print("Please enter numeric values.")
