# Handwritten Digit Recognizer ✍️

A small computer vision project: the model looks at tiny 8x8 pictures of
handwritten numbers and guesses which digit (0–9) each one is.

## What it does

- Loads the digits dataset that comes with scikit-learn (no download needed)
- Turns each image into 64 pixel values
- Trains a Logistic Regression model
- Prints the accuracy and compares real vs predicted digits

## How to run it

```bash
pip install -r requirements.txt
python recognize_digits.py
```

## What I learned

- An image is really just a grid of numbers
- Even a simple model can read handwriting pretty well
- How to check results by comparing predictions with the real answers

## Ideas for later

- Show the images that the model got wrong with matplotlib
- Try a small neural network (MLPClassifier) and compare
