import pickle
import numpy as np
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier

# Feature names as specified in model context
feature_names = [
    'Age', 'Gender', 'Tenure', 'Usage Frequency', 'Support Calls',
    'Payment Delay', 'Subscription Type', 'Contract Length',
    'Total Spend', 'Last Interaction'
]

# Initialize model template
model = AdaBoostClassifier(
    estimator=DecisionTreeClassifier(max_depth=1),
    n_estimators=50,
    random_state=42
)

# Dummy fit to set internal features/structure
X_dummy = np.random.rand(100, 10)
y_dummy = np.random.randint(0, 2, 100)
model.fit(X_dummy, y_dummy)
model.feature_names_in_ = np.array(feature_names)

# Save to pkl file
with open('ada_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("ada_model.pkl created successfully!")
