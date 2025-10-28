# Step 1: Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn import svm
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import warnings
warnings.filterwarnings('ignore')

# Step 2: Load Dataset
df = pd.read_csv("heart_failure_clinical_records_dataset.csv")

print("\n Dataset Information:")
print(df.info())
print("\nDataset Shape:", df.shape)
print("\nFirst 5 rows:\n", df.head())

# Step 3: Data Analysis & Visualization
plt.figure(figsize=(10, 5))
sns.countplot(x='DEATH_EVENT', data=df, palette=['#00b4d8', '#ff595e'])
plt.title("Death Event Distribution (0 = Survived, 1 = Died)")
plt.show()

plt.figure(figsize=(10, 6))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

# Step 4: Feature and Target Split
X = df.drop('DEATH_EVENT', axis=1)
y = df['DEATH_EVENT']

# Step 5: Data Preprocessing (Scaling)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Step 6: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)

# ================================================================
# MACHINE LEARNING MODEL: SUPPORT VECTOR MACHINE (SVM)
# ================================================================
print("\n Training Support Vector Machine Model...")
svm_model = svm.SVC(kernel='rbf', probability=True, random_state=42)
svm_model.fit(X_train, y_train)
y_pred_svm = svm_model.predict(X_test)

print("\n SVM Model Evaluation:")
print("Accuracy:", accuracy_score(y_test, y_pred_svm))
print("\nClassification Report:\n", classification_report(y_test, y_pred_svm))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred_svm))

# ================================================================
# DEEP LEARNING MODEL: ARTIFICIAL NEURAL NETWORK (ANN)
# ================================================================
print("\n Building Artificial Neural Network Model...")

# Step 1: Define model
ann_model = Sequential([
    Dense(16, activation='relu', input_shape=(X_train.shape[1],)),
    Dropout(0.2),
    Dense(8, activation='relu'),
    Dropout(0.2),
    Dense(1, activation='sigmoid')
])

# Step 2: Compile model
ann_model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Step 3: Early stopping to prevent overfitting
early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

# Step 4: Train model
history = ann_model.fit(
    X_train, y_train,
    epochs=100,
    batch_size=16,
    validation_data=(X_test, y_test),
    callbacks=[early_stop],
    verbose=1
)

# Step 5: Evaluate model
loss, accuracy = ann_model.evaluate(X_test, y_test, verbose=0)
print("\n ANN Model Accuracy:", round(accuracy * 100, 2), "%")

# Step 6: Visualization of training
plt.figure(figsize=(10, 5))
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('Model Accuracy Over Epochs')
plt.legend()
plt.show()

plt.figure(figsize=(10, 5))
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Model Loss Over Epochs')
plt.legend()
plt.show()

# Step 7: Prediction Example
y_pred_ann = (ann_model.predict(X_test) > 0.5).astype(int)

print("\n ANN Model Classification Report:")
print(classification_report(y_test, y_pred_ann))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_ann))

# Step 8: Model Comparison
svm_acc = accuracy_score(y_test, y_pred_svm) * 100
ann_acc = accuracy * 100

print("\n Model Comparison Summary:")
print(f"SVM Model Accuracy : {svm_acc:.2f}%")
print(f"ANN Model Accuracy : {ann_acc:.2f}%")

# Step 9: Save Models
import joblib
joblib.dump(svm_model, "heart_failure_svm_model.pkl")
ann_model.save("heart_failure_ann_model.h5")

print("\n Models saved successfully: 'heart_failure_svm_model.pkl' & 'heart_failure_ann_model.h5'")
