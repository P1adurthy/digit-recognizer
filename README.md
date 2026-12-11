# Digit Recognizer

I wanted to see if a simple model could read handwritten numbers, so I tried it on the small digits dataset that comes with scikit learn. Every image is just 8x8 pixels, which turns into 64 numbers the model can learn from.

I used logistic regression and it gets around 96% right, which honestly surprised me for something this simple.

To run it:

```
pip install -r requirements.txt
python recognize_digits.py
```

Next I'd like to try a small neural network on it and see how much better it does.
