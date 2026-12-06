import torch
text = "hello world"
vocab = sorted(set(text))
print(vocab)
char_to_id = {char: i for i, char in enumerate(vocab)}
print(char_to_id)
encoded = [char_to_id[char] for char in text]
print(encoded)
data = torch.tensor(encoded)
print(data)

# training examples

x = data[:-1]
y = data[1:]
print(x)
print(y)

# model initialization

model = torch.nn.Embedding(len(vocab), len(vocab))  #random weight initialization
print(model.weight)

#first forward pass
logits = model(x)
predicted_id = logits[0].argmax().item()
print("Prediction:", repr(vocab[predicted_id]))

# loss calculation

loss = torch.nn.functional.cross_entropy(logits, y)
print("Loss:", loss.item())

#backpropagation

loss.backward()
print(model.weight.grad)

#update the weights

optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
optimizer.step()

print("Updated weights:")
print(model.weight)

#calculate the new loss
logits = model(x)
loss = torch.nn.functional.cross_entropy(logits, y)
print("New Loss:", loss.item())

# training loop

for i in range(5000):
    optimizer.zero_grad()
    logits = model(x)
    loss = torch.nn.functional.cross_entropy(logits, y)
    loss.backward()
    optimizer.step()
print("Final loss:", torch.nn.functional.cross_entropy(model(x), y).item())    

logits = model(x)
predicted_id = logits[0].argmax().item()
print("Trained prediction:", repr(vocab[predicted_id]))

# Generate text
current = char_to_id["h"]
generated = "h"

for i in range(10):
        logits = model (torch.tensor(current))
        probs = torch.softmax(logits, dim=-1)
        current = torch.multinomial(probs, 1).item()
        generated += vocab[current]

print("Generated text:", generated)
