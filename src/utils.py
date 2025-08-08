import torch
import torch.distributed as dist


def average_metrics(metrics: dict, num_samples: int) -> dict[str, float]:
    """Average metrics across all processes in distributed training."""
    if dist.is_initialized():
        total_samples = torch.tensor(num_samples, dtype=torch.float32, device="cuda")
        dist.all_reduce(total_samples, op=dist.ReduceOp.SUM)
        total_samples = total_samples.item()
        for key in metrics:
            tensor = torch.tensor(
                metrics[key] * num_samples, dtype=torch.float32, device="cuda"
            )
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
            metrics[key] = tensor.item() / total_samples
        return metrics
    else:
        return metrics


def collect_bn_stats(train_loader: torch.utils.data.DataLoader,
                     model: torch.nn.Module,
                     device: torch.device):
    model.train()
    with torch.no_grad():
        for data, _ in train_loader:
            data = data.to(device)
            model(data)

        if dist.is_initialized():
            for buffer_name, buffer in model.named_buffers():
                if "running_mean" in buffer_name or "running_var" in buffer_name:
                    buffer.data.div_(dist.get_world_size())
                    torch.distributed.all_reduce(buffer.data, op=dist.ReduceOp.SUM)
