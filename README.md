# Project 2: Logistic Regression Classifier

Welcome to Project 2 of the **100 Projects in 100 Days** journey! In this project, we build a **Logistic Regression Classifier** using TensorFlow 2's Keras API to classify 2D points into binary classes ($0$ or $1$) separated by a sigmoid decision boundary.

---

## 🎯 Goal
Build a single-neuron neural network with a **Sigmoid Activation Function** to learn the linear decision boundary:
$$3x_1 + 2x_2 - 1 = 0$$
from synthetic binary classification data. We verify the model's convergence, check the ratio of its learned parameters, and inspect the decision boundary.

---

## 📖 Background & Mathematical Formulation

### Logistic Regression
Logistic regression predicts the probability $p$ that a given input $(x_1, x_2)$ belongs to Class 1 ($y = 1$). It applies the **Sigmoid** function to a linear combination of inputs:
$$z = w_1 x_1 + w_2 x_2 + b$$
$$p = \sigma(z) = \frac{1}{1 + e^{-z}}$$

Where:
*   $\sigma(z)$ outputs a probability between $0$ and $1$.
*   If $p \ge 0.5$, we predict Class 1.
*   If $p < 0.5$, we predict Class 0.
*   The decision boundary is the line where $z = 0$, which is $w_1 x_1 + w_2 x_2 + b = 0$.

### Loss Function (Binary Crossentropy)
Instead of Mean Squared Error, classification uses the **Binary Crossentropy (Log Loss)** function to measure how well the predicted probabilities match the binary labels:
$$\text{Loss} = -\frac{1}{N} \sum_{i=1}^{N} \left[ y_i \log(p_i) + (1 - y_i) \log(1 - p_i) \right]$$

---

## 🛠️ Implementation Details

*   **Framework**: TensorFlow 2 (Keras API)
*   **Dataset**: 200 synthetic 2D points $(x_1, x_2) \in [-3, 3]^2$. Target labels are assigned probabilistically according to $p = \sigma(3x_1 + 2x_2 - 1)$.
*   **Model Architecture**: A Sequential model consisting of a single `Dense` layer with `units=1` and `activation='sigmoid'`.
*   **Optimizer**: SGD (Stochastic Gradient Descent) with a learning rate of $0.1$.
*   **Loss**: `binary_crossentropy`
*   **Epochs**: 200
*   **Batch Size**: 16

---

## ⚙️ Running the Project

To run this project, execute the Python script from the workspace directory:

```bash
# Navigate to the workspace and execute main.py
python 02_logistic_regression/main.py
```

### Dependencies
Make sure you have the required dependencies installed:
```bash
pip install tensorflow numpy matplotlib
```

---

## 📊 Results & Visualization

Upon completion of training, the model outputs the final learned parameters, evaluates two test points, and saves a high-quality visualization to `logistic_results.png`.

The visualization contains:
1.  **Training Metrics Curves**: Shows the Binary Crossentropy loss decreasing and the accuracy climbing over 200 epochs.
2.  **Decision Boundary Comparison**: Scatter plot showing the binary class data points, the true decision boundary line ($3x_1 + 2x_2 - 1 = 0$), and the model's learned decision boundary line ($w_1 x_1 + w_2 x_2 + b = 0$).

### Generated Visualization
![Logistic Regression Results](logistic_results.png)
