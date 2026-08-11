import numpy as np
import matplotlib.pyplot as plt

# XOR dataset
xor_x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
xor_y = np.array([[0], [1], [1], [0]])

# AND dataset
and_x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
and_y = np.array([[0], [0], [0], [1]])

# OR dataset
or_x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
or_y = np.array([[0], [1], [1], [1]])

def sigmoid(x):
    return 1 / (1 + np.exp(-x))
    
def sigmoid_derivative(x):
    return sigmoid(x) * (1 - sigmoid(x))

def tanh(x):
    return (np.exp(x) - np.exp(-x)) / (np.exp(x) + np.exp(-x))

def tanh_derivative(x):
    return 1 - (tanh(x) ** 2)

def relu(x):
    return np.maximum(0, x)

def relu_derivative(x):
    return np.where(x > 0, 1, 0)

# Mean Squared Error (MSE) loss function
def MSE(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)

# Layer class for the neural network
class Layer:
    def __init__(self, input_size, output_size, activation_function, activation_derivative):
        self.weights = np.random.randn(input_size, output_size) * np.sqrt(2 / input_size)
        self.bias = np.zeros(output_size)
        self.activation_function = activation_function
        self.activation_derivative = activation_derivative
        self.input = None
        self.output = None
        self.momentum = 0.9
        self.prev_weights = np.zeros_like(self.weights)
        self.prev_bias = np.zeros_like(self.bias)

    # Forward pass of the layer
    def forward(self, x):
        self.input = x
        self.output = self.activation_function(np.dot(x, self.weights) + self.bias)
        return self.output

    # Backward pass of the layer
    def backpropagation(self, loss_derivative):
        # Calculate the derivative of the loss with respect to the activation output
        output_derivative = loss_derivative * self.activation_derivative(self.output)

        # Gradients for weights and bias
        weights = np.dot(self.input.T, output_derivative)
        bias = np.sum(output_derivative, axis=0)

        # Return the gradient of the loss with respect to input
        input = np.dot(output_derivative, self.weights.T)
        return input, weights, bias

    # Update the layer's weights and bias with momentum
    def update_with_momentum(self, weights, bias, learning_rate):
        # Update the previous weights and bias
        self.prev_weights = self.momentum * self.prev_weights + weights
        self.prev_bias = self.momentum * self.prev_bias + bias
        # Update the weights and bias 
        self.weights -= learning_rate * self.prev_weights
        self.bias -= learning_rate * self.prev_bias

    # Update the layer's weights and bias without momentum
    def update_without_momentum(self, weights, bias, learning_rate):
        self.weights -= learning_rate * weights
        self.bias -= learning_rate * bias

# Model class for the neural network
class Model:
    def __init__(self, layers, learning_rate=0.1, epochs=500):
        self.layers = layers
        self.learning_rate = learning_rate
        self.epochs = epochs

    # Forward pass of the model
    def forward(self, input):
        for layer in self.layers:
            input = layer.forward(input)
        return input

    # Training of the model
    def train(self, input, expected_output):
        loss_history = []  # Array to store loss values
        # Training loop
        for epoch in range(self.epochs):
            # Forward pass
            epoch_output = self.forward(input)
            # Calculate loss
            loss = MSE(expected_output, epoch_output)
            loss_history.append(loss)
            # Calculate loss derivative
            loss_derivative = 2 * (epoch_output - expected_output) / expected_output.size
            # Backward pass
            for layer in reversed(self.layers):
                loss_derivative, weights, bias = layer.backpropagation(loss_derivative)
                # Update weights and bias without momentum or with momentum
                # layer.update_without_momentum(weights, bias, self.learning_rate)
                layer.update_with_momentum(weights, bias, self.learning_rate)

            if epoch % 100 == 0 or epoch == self.epochs - 1:
                print(f'Epoch: {epoch}, Loss: {loss}')
        
        # Final forward pass and output
        final_output = self.forward(input)
        print(f"Final Output:\n{final_output}")
        threshold = 0.5
        binary_output = (final_output >= threshold).astype(int)
        print(f"Final binary Output:\n{binary_output}")

        # Plot the loss
        self.plot_loss(loss_history)

    # Plot function
    def plot_loss(self, loss_history):
        plt.plot(range(len(loss_history)), loss_history)
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Loss vs Epochs')
        plt.grid(True)
        plt.show()

def main():
    # First model with ReLu and sigmoid activation functions
    model1 = Model([
        Layer(2, 4, relu, relu_derivative),
        Layer(4, 1, sigmoid, sigmoid_derivative)
    ], learning_rate=0.1, epochs=500)
    # Second model with tanh and sigmoid activation functions
    model2 = Model([
        Layer(2, 4, tanh, tanh_derivative),
        Layer(4, 1, sigmoid, sigmoid_derivative)
    ], learning_rate=0.1, epochs=500)

    # Training XOR dataset
    model1.train(xor_x, xor_y)
    model2.train(xor_x, xor_y)

    # Training AND dataset
    # model1.train(and_x, and_y)
    # model2.train(and_x, and_y)

    # Training OR dataset
    # model1.train(or_x, or_y)
    # model2.train(or_x, or_y)

main()