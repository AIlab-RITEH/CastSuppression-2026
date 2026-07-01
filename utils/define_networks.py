from torch import nn
from model.generator import ResnetGenerator, UNetGenerator
from model.discriminator import PatchGANDiscriminator
from model.diffusion_unet import DiffusionUnetModel
from model.classifier import ResNet
from model.neural_diffusion.sample_predictor import SamplePredictorSingle, SamplePredictorDual
from model.neural_diffusion.flow import Flow, AffineFlow
from model.neural_diffusion.fwd_marginal_distribution import AffineFMD, OptimalTransportFMD
from model.neural_diffusion.volatility_function import VolatilityLinSNR
import copy
from model.neural_diffusion.fmd_model import FMDModelDiffusionUnet, FMDModelUnet
from torchvision.models import resnet18, resnet34, resnet50, ResNet18_Weights, ResNet34_Weights, ResNet50_Weights


def define_discriminator(config: dict, device: str = "cpu") -> nn.Module:
    discriminator_type = config["discriminator_type"]
    if discriminator_type == "patch_gan":
        model = PatchGANDiscriminator(
            config["discriminator_image_in_channels"],
            config["n_discriminator_features"],
            config["n_discriminator_layers"],
            getattr(nn, config["discriminator_norm_layer"]),
            config["discriminator_padding_mode"]
        )
    else:
        raise NotImplementedError(f"{discriminator_type} discriminator not implemented")
    return model.to(device)



def define_generator(config: dict, device: str = "cpu") -> nn.Module:
    generator_type = config["generator_type"]
    if generator_type == "resnet_generator":
        model = ResnetGenerator(
            image_in_channels=config["generator_image_in_channels"],
            image_out_channels=config["generator_image_out_channels"],
            n_generator_features=config["resnet_generator_n_features"],
            norm_layer=getattr(nn, config["generator_norm_layer"]),
            use_dropout=config["generator_use_dropout"],
            dropout_rate=config["generator_dropout_rate"],
            n_resnet_blocks=config["resnet_generator_n_resnet_blocks"],
            padding_mode=config["generator_padding_mode"]
        )
    elif generator_type == "unet_generator":
        model = UNetGenerator(
            image_in_channels=config["generator_image_in_channels"],
            image_out_channels=config["generator_image_out_channels"],
            channels=config["unet_generator_starting_channels"],
            n_downsample=config["unet_generator_n_downsample"],
            norm_layer=getattr(nn, config["generator_norm_layer"]),
            use_dropout=config["generator_use_dropout"],
            dropout_rate=config["generator_dropout_rate"]
        )
    else:
        raise NotImplementedError(f"{generator_type} generator not implemented")
    return model.to(device)



def define_diffusion_unet(config: dict, device: str = "cpu") -> nn.Module:
    model = DiffusionUnetModel(
        in_channels = config["in_channels"],
        model_features = config["model_features"],
        out_channels = config["out_channels"],
        n_resnet_blocks = config["n_resnet_blocks"],
        attention_resolutions = config["attention_resolutions"],
        dropout = config["dropout"],
        channel_mult = config["channel_mult"],
        do_conv_resample = config["do_conv_resample"],
        dims = config["dims"],
        num_heads = config["num_heads"],
        num_head_channels = config["num_head_channels"],
        num_heads_upsample = config["num_heads_upsample"],
        use_scale_shift_norm = config["use_scale_shift_norm"],
        use_resblock_updown = config["use_resblock_updown"],
        use_new_attention_order = config["use_new_attention_order"],
    )
    return model.to(device)

def define_classifier(
        name,
        num_classes,
        backbone_out_features,
        freeze,
        get_latent_vector,
        device="cpu"
    ) -> nn.Module:

    if name == 'resnet18':
        model = ResNet(resnet18(weights=ResNet18_Weights.DEFAULT), num_classes, backbone_out_features, freeze, get_latent_vector)
    elif name == 'resnet34':
        model = ResNet(resnet34(weights=ResNet34_Weights.DEFAULT), num_classes, backbone_out_features, freeze, get_latent_vector)
    elif name == 'resnet50':
        model = ResNet(resnet50(weights=ResNet50_Weights.DEFAULT), num_classes, backbone_out_features, freeze, get_latent_vector)
    else:
        raise NotImplementedError
    
    return model.to(device)


def build_nfbm_component(config: dict, prefix: str):
    """Generic builder that returns a raw model (UNetGenerator or DiffusionUnetModel)."""
    arch_type = config[f"{prefix}_architecture_type"] #Key was "sample_predictor_type" before if keyerror occurs

    if arch_type == "unet_generator":
        return UNetGenerator(
            image_in_channels=config[f"{prefix}_image_in_channels"],
            image_out_channels=config[f"{prefix}_image_out_channels"],
            channels=config[f"{prefix}_model_first_conv_features"],
            n_downsample=config[f"{prefix}_unet_generator_n_downsample"],
            norm_layer=getattr(nn, config[f"{prefix}_norm_layer"]),
            use_dropout=config[f"{prefix}_use_dropout"],
            dropout_rate=config[f"{prefix}_dropout_rate"],
        )

    elif arch_type == "diffusion_unet":
        return DiffusionUnetModel(
            in_channels=config[f"{prefix}_image_in_channels"],
            model_features=config[f"{prefix}_model_first_conv_features"],
            out_channels=config[f"{prefix}_image_out_channels"],
            n_resnet_blocks=config[f"{prefix}_n_resnet_blocks"],
            attention_resolutions=config[f"{prefix}_attention_resolutions"],
            dropout=config[f"{prefix}_dropout_rate"],
            channel_mult=config[f"{prefix}_channel_mult"],
            do_conv_resample=config[f"{prefix}_do_conv_resample"],
            dims=config[f"{prefix}_dims"],
            num_heads=config[f"{prefix}_num_heads"],
            num_head_channels=config[f"{prefix}_num_head_channels"],
            num_heads_upsample=config[f"{prefix}_num_heads_upsample"],
            use_scale_shift_norm=config[f"{prefix}_use_scale_shift_norm"],
            use_resblock_updown=config[f"{prefix}_use_resblock_updown"],
            use_new_attention_order=config[f"{prefix}_use_new_attention_order"],
        )

    else:
        raise NotImplementedError(f"{arch_type} for {prefix} not implemented")


def build_fwd_marginal_distribution(config: dict):
    fwd_type = config["fwd_marginal_distr_type"]

    if fwd_type == "affine_fmd":
        mu_model = build_nfbm_component(config, "fmd_mu")
        sigma_model = build_nfbm_component(config, "fmd_sigma")

        fmd_mu = (
            FMDModelUnet(mu_model)
            if config["fmd_mu_architecture_type"] == "unet_generator"
            else FMDModelDiffusionUnet(mu_model)
        )

        fmd_sigma = (
            FMDModelUnet(sigma_model)
            if config["fmd_sigma_architecture_type"] == "unet_generator"
            else FMDModelDiffusionUnet(sigma_model)
        )

        return AffineFMD(fmd_mu, fmd_sigma, config["fmd_delta"])

    elif fwd_type == "ot_fmd":
        return OptimalTransportFMD()

    else:
        raise NotImplementedError(f"{fwd_type} FMD type not implemented")


def build_volatility_function(config: dict):
    vol_type = config["volatility_function_type"]

    if vol_type == "diffusion_unet":
        raise NotImplementedError("No neural net yet implemented for the volatility function")
    elif vol_type == "volatility_lin_snr":
        return VolatilityLinSNR()
    else:
        raise NotImplementedError(f"{vol_type} volatility function not implemented")


def define_NFBM_flow(config: dict, device: str = "cpu") -> Flow:
    fwd_marginal_distr = build_fwd_marginal_distribution(config)
    volatility_function = build_volatility_function(config)

    if config["flow_type"] == "affine_flow":
        flow = AffineFlow(fwd_marginal_distr, volatility_function)
    else:
        raise NotImplementedError(f"{config['flow_type']} Flow type not implemented")

    flow.to(device)

    return flow


def define_NFBM_sample_predictor(config: dict, device: str) -> nn.Module:
    predictor_model = build_nfbm_component(config, "sample_predictor")

    if config["sample_predictor_architecture_type"] == "unet_generator":
        predictor_model_wrapped = predictor_model
    elif config["sample_predictor_architecture_type"] == "diffusion_unet":
        predictor_model_wrapped = predictor_model
    else:
        raise ValueError(f"Unknown sample_predictor_type: {config['sample_predictor_type']}")

    if config["sample_predictor_predicts_only_nocast"]:
        predictor = SamplePredictorSingle(predictor_model_wrapped)
    else:
        predictor = SamplePredictorDual(
            predictor_model_wrapped, copy.deepcopy(predictor_model_wrapped)
        )

    return predictor.to(device)
