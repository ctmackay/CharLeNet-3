import torch
import torch.nn as nn
from torchvision import models

class AestheticModel(nn.Module):
    """
    Regression model for aesthetic rating using a pre-trained ResNet backbone.
    Outputs a single scalar value representing the aesthetic score.
    """
    def __init__(self, backbone_name='resnet50', pretrained=True):
        super(AestheticModel, self).__init__()

        # Load pre-trained backbone
        if backbone_name == 'resnet50':
            self.backbone = models.resnet50(weights='DEFAULT' if pretrained else None)
            num_features = self.backbone.fc.in_features
            # Replace the final FC layer with a regression head
            self.backbone.fc = nn.Sequential(
                nn.Linear(num_features, 512),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(512, 1)
            )
        else:
            raise ValueError(f"Backbone {backbone_name} not supported in this implementation.")

    def forward(self, x):
        return self.backbone(x)

if __name__ == "__main__":
    # Quick test
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AestheticModel(pretrained=False).to(device)

    # Dummy input (batch_size=2, 3 channels, 224x224)
    dummy_input = torch.randn(2, 3, 224, 224).to(device)

    try:
        output = model(dummy_input)
        print(f"Forward pass successful!")
        print(f"Output shape: {output.shape}")
        print(f"Predicted scores: {output.flatten().tolist()}")
    except Exception as e:
        print(f"Test failed: {e}")
