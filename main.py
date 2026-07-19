from train import train, test, model,used_device
import torch as t
import os

def main():
    MODEL_PATH = "hand_digit_cnn.pth"

    if not os.path.exists(MODEL_PATH):
        print("Model not found. Training...\n")

        for epoch in range(1, 11):
            train(epoch)
            test()

        t.save(model.state_dict(), MODEL_PATH)

    else:
        print("Loading existing model...\n")
        model.load_state_dict(t.load(MODEL_PATH, map_location=used_device))

    model.eval()