import torch
import torch.nn as nn
import numpy as np

no_of_layers=input("no. of layers:" )
lyr=int(no_of_layers)

layer=[]
i_neuron=int(2)
f_neuron=int(1)

print(f"There are {lyr-2} hidden layers. Enter the neurons you want in these layers")


for i in range(lyr-1):
    a=i+1
    if i==0:
       op_neurons = input(f"enter the nuerons in layer {str(a)}: ") 
       op_neurons = int(op_neurons)
       layer.append(nn.Linear(i_neuron, op_neurons))
       layer.append(nn.ReLU())
    elif i==lyr-2:
        layer.append(nn.Linear(op_neurons, f_neuron))
        layer.append(nn.Sigmoid())
    else:
        inp_neurons = int(op_neurons)
        op_neurons = input(f"enter the nuerons in layer {str(a)}: ")
        op_neurons=int(op_neurons)
        layer.append(nn.Linear(inp_neurons, op_neurons))
        layer.append(nn.ReLU())

model = nn.Sequential(*layer)

inputs=torch.tensor([
    [0.0,0.0],
    [0.0,1.0],
    [1.0,0.0],
    [1.0,1.0],
    ])
and_gate=torch.tensor([
    [0.0],
    [0.0],
    [0.0],
    [1.0],
    ])

epochs=500
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.005)

for epoch in range(epochs):
    pred = model(inputs)
    loss = criterion(pred, and_gate)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch+1)%100 == 0:
        print(f"after [{epoch+1}] epochs loss is {loss.item():.4f}" )

with torch.no_grad():
    fin_pred = model(inputs)
    for i in range(len(inputs)):
        out=fin_pred[i]
        print(f"final predections for {inputs[i]} raw predictions are {out} which is close to {out.round()} ")





