
import json
import torch

from modules.data_handler import DataHandler
from modules.experiment_handler import ExperimentHandler


def main():

    config_path = "./template.json"

    # Load configuration
    with open(config_path, "r") as f:
        config = json.load(f)

    # Temporarily use batch size 1 for GPU testing
    config["hyperparameter"]["training"]["batch_size"] = 1

    print("Loading PEMS04 dataset...")

    # Load actual dataset
    data = DataHandler(config)

    # Initialize model without starting training
    experiment = ExperimentHandler(
        config,
        data,
        result_manager=None
    )

    model = experiment.model
    device = experiment.device

    model.eval()

    print("\nDevice:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(device))
        torch.cuda.reset_peak_memory_stats(device)

    # Get one real PEMS04 batch
    x, y = next(iter(data.train_loader))

    x = x.to(device)
    y = y.to(device)

    print("\nInput shape:", tuple(x.shape))
    print("Target shape:", tuple(y.shape))

    # Capture the dynamic graph output
    graph_info = {}

    generator = model.dynamic_graph_generator

    if generator is None:
        raise RuntimeError("Dynamic graph generator is not initialized.")

    def capture_graph(module, inputs, output):
        row_sums = output.sum(dim=-1)

        graph_info["shape"] = tuple(output.shape)
        graph_info["finite"] = torch.isfinite(output).all().item()
        graph_info["row_sum_min"] = row_sums.min().item()
        graph_info["row_sum_max"] = row_sums.max().item()

    hook = generator.register_forward_hook(capture_graph)

    try:
        # Forward pass only: no training or weight updates
        with torch.inference_mode():
            prediction = model(x)
    finally:
        hook.remove()

    print("\n---------- RESULTS ----------")

    print("Dynamic graph shape:", graph_info["shape"])
    print("Dynamic graph finite:", graph_info["finite"])
    print("Graph row sum minimum:", graph_info["row_sum_min"])
    print("Graph row sum maximum:", graph_info["row_sum_max"])

    print("\nPrediction shape:", tuple(prediction.shape))
    print("Target shape:", tuple(y.shape))

    print(
        "Prediction finite:",
        torch.isfinite(prediction).all().item()
    )

    print("Output matches target:", prediction.shape == y.shape)

    if device.type == "cuda":
        memory = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        print(f"\nPeak GPU memory allocated: {memory:.2f} GB")

    # Basic validation
    assert graph_info["shape"] == (
        x.shape[0], x.shape[1], x.shape[2], x.shape[2]
    ), "Unexpected dynamic graph shape"

    assert graph_info["finite"], "Dynamic graph contains NaN or Inf"

    assert prediction.shape == y.shape, "Prediction and target shapes differ"

    assert torch.isfinite(prediction).all().item(), "Prediction contains NaN or Inf"

    print("\nSUCCESS: Full model forward pass completed!")


if __name__ == "__main__":
    main()
