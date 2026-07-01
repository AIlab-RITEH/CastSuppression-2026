from torch import nn


def use_bias(norm_layer: nn.Module) -> bool:
    if norm_layer == nn.InstanceNorm2d:
        return True
    elif norm_layer == nn.BatchNorm2d:
        return False
    else:
        raise NotImplementedError(
            "Please specify valid norm layer. (BatchNorm2d or InstanceNorm2d)"
        )


def activation_function_based_on_model_type(model_type: str) -> nn.Module:
    if model_type == "generator":
        return nn.ReLU(inplace=True)
    elif model_type == "discriminator":
        return nn.LeakyReLU(0.2, inplace=True)
    else:
        raise NotImplementedError(
            "Please specify valid model type. (generator or discriminator)"
        )
