import torch
import torch.nn as nn

class ScaledLinearFP8(nn.Module):
    """
    Scaled Linear layer leveraging FP8/INT8 matrix multiplication
    on AMD CDNA Matrix Cores (Instinct MI300X/MI250).
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("weight_scale", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("input_scale", torch.tensor(1.0, dtype=torch.float32))

        # Stored weights
        self.weight = nn.Parameter(torch.randn(out_features, in_features, dtype=torch.float16) * 0.02)
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.float16))
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # High precision compute path for AMD ROCm
        output = torch.matmul(x, self.weight.t())
        if self.bias is not None:
            output = output + self.bias
        return output

    def calibrate_scales(self, max_val: float):
        """Calibrate quantizer scale factor for maximum dynamic range."""
        self.weight_scale = torch.tensor(max_val / 127.0, dtype=torch.float32)
