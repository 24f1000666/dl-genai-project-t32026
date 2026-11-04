import segmentation_models_pytorch as smp

def get_unet_resnet34(num_classes=4):
    return smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=3,
        classes=num_classes
    )

def get_unetpp_efficientnet(num_classes=4):
    return smp.UnetPlusPlus(
        encoder_name="efficientnet-b3",
        encoder_weights="imagenet",
        in_channels=3,
        classes=num_classes
    )

def get_deeplabv3p_resnet34(num_classes=4):
    return smp.DeepLabV3Plus(
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=3,
        classes=num_classes
    )