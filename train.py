import torch as t
from torch import nn, optim
from model import CNN
from dataset_loader import loader

used_device = t.device("cuda" if t.cuda.is_available() else "cpu")

model = CNN().to(used_device)

optimizer = optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.CrossEntropyLoss()

def train(epoch):
    model.train()

    for batch_idx, (data, target) in enumerate(loader["train"]):
        data = data.to(used_device)
        target = target.to(used_device)

        optimizer.zero_grad()

        output = model(data)
        loss = loss_fn(output, target)

        loss.backward()
        optimizer.step()

        if batch_idx % 20 == 0:
            print(
                f"Train Epoch: {epoch} "
                f"[{batch_idx * len(data)}/{len(loader['train'].dataset)} "
                f"({100. * batch_idx / len(loader['train']):.0f}%)] "
                f"Loss: {loss.item():.6f}"
            )

def test():
    model.eval()

    test_loss = 0
    correct = 0

    with t.no_grad():
        for data, target in loader["test"]:
            data = data.to(used_device)
            target = target.to(used_device)

            output = model(data)

            test_loss += loss_fn(output, target).item()

            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()

    test_loss /= len(loader["test"])

    print(
        f"Test Loss: {test_loss:.4f}\n"
        f"Accuracy: ({correct}/{len(loader['test'].dataset)}) = "
        f"{100. * correct / len(loader['test'].dataset):.2f}%"
    )
