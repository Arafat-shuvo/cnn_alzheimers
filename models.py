"""Seven segmentation architectures for single-channel LGG FLAIR MRI."""
import segmentation_models_pytorch as smp

MODEL_NAMES = (
    "unet", "unetplusplus", "attention_unet",
    "deeplabv3plus", "fpn", "pspnet", "manet",
)

MODEL_INFO = {
    "unet": "U-Net — symmetric encoder-decoder with skip connections",
    "unetplusplus": "U-Net++ — nested dense skip pathways",
    "attention_unet": "Attention U-Net — U-Net decoder with SCSE attention",
    "deeplabv3plus": "DeepLabV3+ — atrous spatial pyramid pooling and decoder",
    "fpn": "FPN — multi-scale feature pyramid decoder",
    "pspnet": "PSPNet — pyramid scene parsing pooling",
    "manet": "MAnet — multi-scale attention decoder",
}

def build_model(name: str, encoder: str = "resnet34", in_channels: int = 1,
                classes: int = 1):
    """Build a binary segmentation model. No pretrained weights are downloaded."""
    name = name.lower()
    common = dict(encoder_name=encoder, encoder_weights=None,
                  in_channels=in_channels, classes=classes, activation=None)
    if name == "unet":
        return smp.Unet(**common)
    if name == "unetplusplus":
        return smp.UnetPlusPlus(**common)
    if name == "attention_unet":
        return smp.Unet(**common, decoder_attention_type="scse")
    if name == "deeplabv3plus":
        return smp.DeepLabV3Plus(**common)
    if name == "fpn":
        return smp.FPN(**common)
    if name == "pspnet":
        return smp.PSPNet(**common)
    if name == "manet":
        return smp.MAnet(**common)
    raise ValueError(f"Unknown model '{name}'. Choose from: {', '.join(MODEL_NAMES)}")
