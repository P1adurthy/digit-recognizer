from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# tiny 8x8 pictures of handwritten numbers, comes with sklearn
digits = load_digits()

X_train, X_test, y_train, y_test = train_test_split(digits.data, digits.target, test_size=0.2)

model = LogisticRegression(max_iter=5000)
model.fit(X_train, y_train)

print("accuracy:", round(model.score(X_test, y_test), 2))
print("model guessed", model.predict(X_test[:1])[0], "and the real answer is", y_test[0])
