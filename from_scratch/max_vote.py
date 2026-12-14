
from numpy import dtype
import math
import numpy as np

#defining sigmoid function
def sigmoid(x):
    x = max(-500.0, min(500.0, x))
    return 1.0 / (1.0 + math.exp(-x))

#defing a layer class that takes in incoming inputs and neurons 
class layer:
    def __init__(self, incoming_inputs, n_neurons, biases=None, weights=None):
        if weights is not None:
            self.weights=np.array(weights, dtype=float)
    #this step is important because weights and biases are not always set to none, if backpropagation is being done or we intialize them to some known values
        else:
            import random
            self.weights = np.array([[random.uniform(-1, 1) for _ in range(incoming_inputs)]for _ in range(n_neurons)], dtype=float )
            #initialises a incoming_inputs*n_neurons matrix for weights
        if biases is not None:
            self.biases= np.arrat(biases, dtype=float)
        else:
            import random
            self.biases= np.zeros(n_neurons)
    
    #defining a forward pass function that outputs individual 'z' and 'a' values for the next layer of neurons
    def forward(self, inputs):
        self.prev_inputs=np.array(inputs, dtype=float)
        self.next_output=[]
        for i in range(len(self.weights)):
            z=sum(b*w for b,w in zip(inputs, self.weights[i]))
            z+=self.biases[i]
            self.next_output.append(sigmoid(z))
        self.next_output = np.array(self.next_output, dtype=float)
        return self.next_output
        # next_output becomes the final values after the matrix multiplication


# now initializing the whole network with a new class

class network:
    def __init__(self, total_layers):
        self.total_layers=total_layers

    def forwardpass(self, inputs, epoch=100):
        self.activations=[]
        current = inputs
        for i in range(len(self.total_layers)):
            current = self.total_layers[i].forward(current)
# this takes in all the "current" values and inputs in forward function defined in layer class and stores next_output back to "current" 
            self.activations.append(current)
        return (current)
        
    def train(self, tr_data, epoch=1000, lr=0.5 ):
        #initialising a for loop that counts the number of times our data is used to do back prop
        for epochs in range (epoch):
            loss_fc=0
            for inputs, target in tr_data:
              prediction=self.forwardpass(inputs)
              prediction = np.array(prediction)
              target = np.array([target]) if np.isscalar(target) else np.array(target)
              error=target-prediction
              #claculating the loss function and upodating it at every epoch
              loss_fc+=np.sum(error**2)
              #calculating delta which is derived based on our sigmoid function
              delta=-2*(target-prediction)*(prediction)*(1-prediction)
              for i in range (len(self.total_layers)-1,-1,-1):
                current_layer = self.total_layers[i]
                inp = current_layer.prev_inputs
                #calculating new weights 
                for j in range(len(current_layer.weights)):
                    grad_w=delta[j]*inp
                    current_layer.weights[j]-= lr*grad_w
                #calculating new biases
                current_layer.biases -= lr * delta
                #updating the delta values at every layer 
                if i > 0:
                        prev_act = self.activations[i - 1]
                        # for each input neuron k, sum over output neurons j: W[j][k]*delta[j]
                        delta_prev = np.dot(delta, current_layer.weights) 
                         # shape = (n_inputs_to_this_layer,)
                        delta = delta_prev * prev_act * (1 - prev_act)
            if (epochs + 1) % 200 == 0:
                print(f"Epoch {epochs+1}, Loss: {loss_fc:.6f}")

and_data = [
    ([0, 0], 0),
    ([0, 1], 0),
    ([1, 0], 0),
    ([1, 1], 1),
]

xor_data = [
    ([0, 0], 0),
    ([0, 1], 1),
    ([1, 0], 1),
    ([1, 1], 0),
]

max_vote = [
    ([0,0,0], 0),
    ([0,0,1], 0),
    ([0,1,0], 0),
    ([0,1,1], 1),
    ([1,0,0], 0),
    ([1,0,1], 1),
    ([1,1,0], 1),
    ([1,1,1], 1),
]


#initialising the 3 network. the number of layers is arbitrary and can chosen to be as many as needed
p_and = network([
    layer(3,8),
    layer(8,16),
    layer(16,8),
    layer(8,1),
])

# this simple line give out the final result after going through all the layers


print("=== MAX VOTE ===")

p_and.train(max_vote)
for inputs, _ in max_vote:
    print(f" {inputs} -> {p_and.forwardpass(inputs)}")
