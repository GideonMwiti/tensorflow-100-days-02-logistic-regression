import os
# Suppress TensorFlow logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

def main():
    print("====================================================")
    print("Project 2: Logistic Regression Classifier")
    print("Goal: Classify 2D points with a Sigmoid Decision Boundary")
    print("====================================================\n")

    # 1. Generate synthetic 2D binary classification data
    np.random.seed(42)
    tf.random.set_seed(42)

    # 200 random 2D points in range [-3, 3]
    X = np.random.uniform(-3, 3, (200, 2))
    
    # True relationship boundary: 3*x1 + 2*x2 - 1 = 0
    # True logits: z = 3*x1 + 2*x2 - 1
    z = 3 * X[:, 0] + 2 * X[:, 1] - 1
    
    # Sigmoid probability: p = 1 / (1 + e^-z)
    p = 1 / (1 + np.exp(-z))
    
    # Binary class labels based on probabilities
    Y = (np.random.uniform(0, 1, 200) < p).astype(np.float32)

    # Split into classes for description
    class_0 = X[Y == 0]
    class_1 = X[Y == 1]
    print(f"Generated 200 data points:")
    print(f" - Class 0: {len(class_0)} points (represented as blue)")
    print(f" - Class 1: {len(class_1)} points (represented as orange)")
    print(f"True decision boundary: 3*x1 + 2*x2 - 1 = 0\n")

    # 2. Build the Logistic Regression Model
    # A single Dense neuron with Sigmoid activation performs logistic regression: y = sigmoid(w1*x1 + w2*x2 + b)
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(2,)),
        tf.keras.layers.Dense(units=1, activation='sigmoid')
    ])

    # 3. Compile the Model
    # We use Stochastic Gradient Descent (SGD) and Binary Crossentropy loss
    optimizer = tf.keras.optimizers.SGD(learning_rate=0.1)
    model.compile(
        optimizer=optimizer,
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    # Custom callback to print progress
    class TrainingLogCallback(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            epoch_num = epoch + 1
            if epoch_num % 25 == 0 or epoch_num == 1:
                print(f"Epoch {epoch_num:3d}/200 - loss: {logs['loss']:.4f} - accuracy: {logs['accuracy']:.4f}")

    # 4. Train the Model
    print("Starting model training...")
    history = model.fit(
        X, Y,
        epochs=200,
        batch_size=16,
        verbose=0,
        callbacks=[TrainingLogCallback()]
    )
    print("Training completed.\n")

    # 5. Extract and Compare Parameters
    weights = model.layers[0].get_weights()
    w1, w2 = weights[0][0][0], weights[0][1][0]
    b = weights[1][0]

    # In logistic regression, the decision boundary is w1*x1 + w2*x2 + b = 0.
    # To compare learned parameters directly to the true values [3, 2, -1],
    # we scale them so that the bias term is normalized to -1 (dividing by -b).
    scale = -b
    print("--- Parameter Verification ---")
    print(f"True relationship: 3.00*x1 + 2.00*x2 - 1.00 = 0")
    print(f"Learned Equation:  {w1:.4f}*x1 + {w2:.4f}*x2 + {b:.4f} = 0")
    if scale > 0:
        w1_norm, w2_norm, b_norm = w1 / scale, w2 / scale, b / scale
        print(f"Normalized Eq:     {w1_norm:.4f}*x1 + {w2_norm:.4f}*x2 + {b_norm:.4f} = 0 (scaled to match bias = -1.0)")
    else:
        print("Note: Bias sign is positive; normalization using -b was skipped.")
    print("")

    # 6. Inference test on unseen test points
    test_points = np.array([
        [2.0, 2.0],   # Deep in Class 1 territory
        [-2.0, -2.0]  # Deep in Class 0 territory
    ])
    predictions = model.predict(test_points, verbose=0)
    print("--- Model Inference ---")
    for i, pt in enumerate(test_points):
        pred_prob = predictions[i][0]
        pred_class = 1 if pred_prob >= 0.5 else 0
        print(f"Point {pt}: Probability of Class 1: {pred_prob:.4f} -> Predicted Class {pred_class}")
    print("")

    # 7. Visualization
    print("Generating and saving decision boundary visualization...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: Loss and Accuracy Curves
    ax1.plot(history.history['loss'], label='Loss (Binary Crossentropy)', color='#d93025', linewidth=2)
    ax1.plot(history.history['accuracy'], label='Accuracy', color='#1e8e3e', linewidth=2)
    ax1.set_title('Training Metrics over Epochs', fontsize=14, fontweight='bold', pad=10)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Metric Value', fontsize=12)
    ax1.grid(True, linestyle='--', alpha=0.5)
    ax1.legend(fontsize=11)
    ax1.set_ylim(0, 1.05)

    # Plot 2: Scatter data and Decision Boundaries
    # Plot Class 0 points
    ax2.scatter(class_0[:, 0], class_0[:, 1], label='Class 0 (y = 0)', color='#1a73e8', edgecolor='w', alpha=0.8, s=45)
    # Plot Class 1 points
    ax2.scatter(class_1[:, 0], class_1[:, 1], label='Class 1 (y = 1)', color='#e37400', edgecolor='w', alpha=0.8, s=45)

    # Generate x1 range to plot boundary lines
    x1_line = np.linspace(-3, 3, 100)
    # True Boundary: 3*x1 + 2*x2 - 1 = 0 => x2 = (-3*x1 + 1)/2
    x2_true = (-3 * x1_line + 1) / 2.0
    # Learned Boundary: w1*x1 + w2*x2 + b = 0 => x2 = (-w1*x1 - b)/w2
    x2_learned = (-w1 * x1_line - b) / w2

    ax2.plot(x1_line, x2_true, label='True Boundary (3x1 + 2x2 - 1 = 0)', color='#5f6368', linestyle='--', linewidth=2)
    ax2.plot(x1_line, x2_learned, label='Learned Boundary', color='#12b5cb', linewidth=2.5)

    ax2.set_xlim(-3.2, 3.2)
    ax2.set_ylim(-3.2, 3.2)
    ax2.set_title('Decision Boundary Comparison', fontsize=14, fontweight='bold', pad=10)
    ax2.set_xlabel('Feature x1', fontsize=12)
    ax2.set_ylabel('Feature x2', fontsize=12)
    ax2.grid(True, linestyle='--', alpha=0.5)
    ax2.legend(fontsize=10, loc='best')

    plt.tight_layout()
    
    # Save path relative to the script directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    plot_path = os.path.join(script_dir, 'logistic_results.png')
    plt.savefig(plot_path, dpi=150)
    print(f"Visualization saved to: {plot_path}")
    print("====================================================")

if __name__ == "__main__":
    main()
