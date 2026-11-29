
import json
import torch

from modules.data_handler import DataHandler
from modules.experiment_handler import ExperimentHandler


def main():

    with open("./template.json", "r") as f:
        config = json.load(f)

    # Test with the actual configured batch size
    # config["hyperparameter"]["training"]["batch_size"] = 2
    config["hyperparameter"]["training"]["batch_size"] = 4

    data = DataHandler(config)

    experiment = ExperimentHandler(
        config,
        data,
        result_manager=None
    )

    model = experiment.model
    optimizer = experiment.optimizer
    device = experiment.device

    model.train()

    x, y = next(iter(data.train_loader))
    x = x.to(device)
    y = y.to(device)

    optimizer.zero_grad(set_to_none=True)

    # Forward pass
    prediction = model(x)

    # Calculate loss
    loss = experiment.loss_fn(prediction, y)

    print("Prediction shape:", tuple(prediction.shape))
    print("Loss:", loss.item())

    # Backward pass
    loss.backward()

    # Check dynamic graph generator gradients
    dynamic_grads = [
        p.grad for p in model.dynamic_graph_generator.parameters()
        if p.requires_grad
    ]

    gradients_available = all(
        g is not None for g in dynamic_grads
    )

    gradients_finite = all(
        torch.isfinite(g).all().item()
        for g in dynamic_grads if g is not None
    )

    print("Dynamic graph gradients available:", gradients_available)
    print("Dynamic graph gradients finite:", gradients_finite)

    assert gradients_available, "Some dynamic graph parameters have no gradients."
    assert gradients_finite, "Dynamic graph gradients contain NaN or Inf."

    # One optimizer update, only in memory; no checkpoint is saved
    optimizer.step()

    print("Device:", device)
    print("SUCCESS: One training step completed!")

    if device.type == "cuda":
        memory = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        print(f"Peak GPU memory: {memory:.2f} GB")


if __name__ == "__main__":
    main()
