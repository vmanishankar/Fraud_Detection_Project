import pandas as pd
from sklearn.tree import DecisionTreeClassifier

# ==========================================
# STEP 1: CREATE A SIMPLE HISTORICAL DATASET
# ==========================================
# We define a few past transactions to train our Machine Learning model.
# Features:
# - amount: Transaction Amount ($)
# - hour: Time of day (0-23)
# - frequency: User Behaviour (how many transactions in the last 24h)
# - is_fraud: Label (0 = Legitimate, 1 = Fraudulent)

historical_data = [
    # Legitimate transactions (Low amount, daytime, low frequency)
    {"amount": 25.0,  "hour": 12, "frequency": 1, "is_fraud": 0},
    {"amount": 42.5,  "hour": 15, "frequency": 2, "is_fraud": 0},
    {"amount": 10.0,  "hour": 9,  "frequency": 1, "is_fraud": 0},
    {"amount": 115.0, "hour": 18, "frequency": 3, "is_fraud": 0},
    {"amount": 8.0,   "hour": 14, "frequency": 2, "is_fraud": 0},
    
    # Fraudulent transactions (High amount, late night, high frequency/velocity)
    {"amount": 1500.0, "hour": 3,  "frequency": 12, "is_fraud": 1},
    {"amount": 2300.0, "hour": 2,  "frequency": 8,  "is_fraud": 1},
    {"amount": 950.0,  "hour": 4,  "frequency": 15, "is_fraud": 1},
    {"amount": 1200.0, "hour": 1,  "frequency": 9,  "is_fraud": 1},
    {"amount": 3100.0, "hour": 23, "frequency": 10, "is_fraud": 1}
]

# Convert the data list into a Pandas DataFrame
df = pd.DataFrame(historical_data)

# Split features (inputs) and target label (output)
features = ["amount", "hour", "frequency"]
X = df[features]
y = df["is_fraud"]

# ==========================================
# STEP 2: CREATE AND TRAIN THE ML MODEL
# ==========================================
# We use a Decision Tree Classifier because it is simple and transparent.
model = DecisionTreeClassifier(random_state=42)
model.fit(X, y)

print("🛡️ Fraud Detection Model trained successfully on historical data!\n")

# ==========================================
# STEP 3: FUNCTION TO PREDICT NEW TRANSACTIONS
# ==========================================
def check_transaction(amount, hour, frequency):
    # Prepare the input for the model
    new_tx = pd.DataFrame([{
        "amount": amount,
        "hour": hour,
        "frequency": frequency
    }])
    
    # Make prediction (0 = Legit, 1 = Fraud)
    prediction = model.predict(new_tx)[0]
    
    print("\n" + "=" * 40)
    print("         TRANSACTION REPORT")
    print("=" * 40)
    print(f"Amount:    ${amount:.2f}")
    print(f"Time:      {hour}:00")
    print(f"Frequency: {frequency} transaction(s) in last 24 hours")
    print("-" * 40)
    
    if prediction == 1:
        print("STATUS:    🚨 SUSPICIOUS (Possible Fraud!)")
    else:
        print("STATUS:    ✅ APPROVED (Legitimate)")
    print("=" * 40 + "\n")

# ==========================================
# STEP 4: INTERACTIVE DEMO
# ==========================================
if __name__ == "__main__":
    print("Let's test the model interactively!")
    try:
        user_amount = float(input("Enter transaction amount ($): "))
        user_hour = int(input("Enter time of transaction (hour 0-23): "))
        user_freq = int(input("Enter user transaction frequency (last 24h): "))
        
        check_transaction(user_amount, user_hour, user_freq)
    except ValueError:
        print("Please enter valid numbers.")
