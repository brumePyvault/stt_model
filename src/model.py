import torch
import torch.nn as nn

from torch.nn.utils.rnn import (
    pack_padded_sequence,
    pad_packed_sequence
)


class SoronexaSTT(nn.Module):

    def __init__(
        self,
        input_features=257,
        hidden_size=256,
        num_layers=3,
        vocab_size=29,
        dropout=0.15
    ):

        super().__init__()

        self.input_features = input_features
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.vocab_size = vocab_size

        # CNN layer 1
        self.conv1 = nn.Conv1d(
            in_channels=input_features,
            out_channels=256,
            kernel_size=5,
            stride=2,
            padding=2
        )

        # CNN layer 2
        self.conv2 = nn.Conv1d(
            in_channels=256,
            out_channels=256,
            kernel_size=3,
            stride=1,
            padding=1
        )

        # Activation function
        self.activation = nn.GELU()

        # Bidirectional recurrent network
        self.gru = nn.GRU(
            input_size=256,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )

        # Character prediction layer
        self.classifier = nn.Linear(
            hidden_size * 2,
            vocab_size
        )

        # Log probabilities for CTC
        self.log_softmax = nn.LogSoftmax(dim=-1)

    def forward(self, features, input_lengths):

        # Input shape: [batch, time, features]

        x = features.transpose(1, 2)

        # Shape: [batch, features, time]

        x = self.conv1(x)

        x = self.activation(x)

        # Update lengths after stride-2 convolution
        output_lengths = (input_lengths + 1) // 2

        # Remove activations beyond each recording's end
        positions = torch.arange(
            x.size(2),
            device=x.device
        )

        padding_mask = (
            positions.unsqueeze(0)
            >= output_lengths.to(x.device).unsqueeze(1)
        )

        x = x.masked_fill(
            padding_mask.unsqueeze(1),
            0.0
        )

        # Second convolution
        x = self.conv2(x)

        x = self.activation(x)

        # Shape: [batch, time, features]

        x = x.transpose(1, 2)

        # Exclude padded frames from the GRU
        packed = pack_padded_sequence(
            x,
            output_lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        # Process speech sequences
        packed_output, _ = self.gru(packed)

        # Restore padded tensor
        x, _ = pad_packed_sequence(
            packed_output,
            batch_first=True
        )

        # Predict character scores
        logits = self.classifier(x)

        # Convert scores into log probabilities
        log_probs = self.log_softmax(logits)

        return log_probs, output_lengths

    def count_parameters(self):

        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )