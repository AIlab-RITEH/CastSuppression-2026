from torch import nn

class ResNet(nn.Module):

    def __init__(self, pretrained_model, num_classes, backbone_out_features=256, freeze=False, get_latent_vector=False):
        super().__init__()
        
        self.get_latent_vector = get_latent_vector
        self.model = pretrained_model
        
        if freeze:
            for param in self.model.parameters():
                param.requires_grad = False
        
        in_features=self.model.fc.in_features
        out_features=backbone_out_features

        self.model.fc = nn.Sequential(
            nn.Linear(in_features=in_features, out_features=out_features),
            nn.ReLU()
        )

        self.classification_head = nn.Sequential(
            nn.Linear(in_features=backbone_out_features, out_features=num_classes)
        )

    def forward(self, x):
        x = self.model(x)

        if self.get_latent_vector:
            return x
        
        return self.classification_head(x)