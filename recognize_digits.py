# Handwritten digit recognizer
# Teach a model to read small 8x8 pictures of handwritten numbers (0-9).

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# 1797 tiny images of digits, built into scikit-learn
digits = load_digits()
X = digits.data     # each image flattened into 64 numbers (pixel brightness)
y = digits.target   # the real digit, 0 to 9

print("Number of images:", len(X))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=0
)

model = LogisticRegression(max_iter=5000)
model.fit(X_train, y_train)

predictions = model.predict(X_test)
print("Accuracy:", round(accuracy_score(y_test, predictions) * 100, 1), "%")

# look at the first 10 test images: what did the model guess?
print("\nReal:     ", y_test[:10].tolist())
print("Predicted:", predictions[:10].tolist())
