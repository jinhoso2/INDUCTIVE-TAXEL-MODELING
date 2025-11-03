import torch
import torch.nn as nn
import torch.nn.functional as F

class CnnLstmModel(nn.Module):
    """
    A 1D CNN followed by an LSTM.
    It takes a sequence of sensor readings and predicts a single vector
    (e.g., position change) at the final time step. (Many-to-One)
    """
    def __init__(self, model_params):
        """
        Initializes the CnnLstmModel.
        
        Args:
            model_params (dict): A dictionary containing model parameters.
                - 'k' (int): Sequence length.
                - 'input_channels' (int): Number of input features (e.g., 1).
                - 'output_dim' (int): Number of output features (e.g., 4).
                - 'cnn_out_channels' (int): Output channels from the CNN block.
                - 'cnn_kernel_size' (int): Kernel size for CNN layers.
                - 'lstm_hidden_size' (int): Hidden size for the LSTM.
                - 'lstm_num_layers' (int): Number of layers for the LSTM.
                - 'dropout_rate' (float): Dropout rate.
        """
        super().__init__()
        self.model_type = "cnn_lstm"
        
        # Load parameters
        self.k = model_params.get('k', 10) # Default k=10 if not provided
        input_channels = model_params['input_channels']
        output_dim = model_params['output_dim']
        cnn_out_channels = model_params.get('cnn_out_channels', 64)
        cnn_kernel_size = model_params.get('cnn_kernel_size', 3)
        lstm_hidden_size = model_params.get('lstm_hidden_size', 128)
        lstm_num_layers = model_params.get('lstm_num_layers', 2)
        dropout_rate = model_params.get('dropout_rate', 0.3)

        # 1D CNN Layers
        # Input shape: (N, C_in, L_in) -> (N, input_channels, k)
        self.conv1 = nn.Conv1d(
            in_channels=input_channels, 
            out_channels=cnn_out_channels, 
            kernel_size=cnn_kernel_size, 
            padding=cnn_kernel_size // 2 # 'same' padding
        )
        self.conv2 = nn.Conv1d(
            in_channels=cnn_out_channels, 
            out_channels=cnn_out_channels * 2, 
            kernel_size=cnn_kernel_size, 
            padding=cnn_kernel_size // 2
        )
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2) # Halves the sequence length
        # Shape after conv2: (N, cnn_out_channels*2, k)
        # Shape after pool: (N, cnn_out_channels*2, k/2)
        
        # LSTM Layer
        # The input feature size for LSTM is the number of channels from the CNN
        lstm_input_size = cnn_out_channels * 2
        self.lstm = nn.LSTM(
            input_size=lstm_input_size, 
            hidden_size=lstm_hidden_size, 
            num_layers=lstm_num_layers, 
            batch_first=True, 
            bidirectional=True,
            dropout=dropout_rate if lstm_num_layers > 1 else 0
        )
        # LSTM Output shape: (N, k/2, lstm_hidden_size * 2)
        
        # Dropout
        self.dropout = nn.Dropout(dropout_rate)
        
        # Output Layer (Many-to-One)
        # We use the output from the *last* time step
        # Input features: lstm_hidden_size * 2 (for bidirectional)
        self.fc = nn.Linear(lstm_hidden_size * 2, output_dim) 
        # Final output shape: (N, output_dim)

    def forward(self, x):
        # x input shape: (N, k, input_channels)
        
        # Permute for Conv1d: (N, L_in, C_in) -> (N, C_in, L_in)
        x = x.permute(0, 2, 1)
        # x shape: (N, input_channels, k)
        
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        # x shape: (N, cnn_out_channels*2, k/2)
        
        # Permute for LSTM: (N, C_out, L_out) -> (N, L_out, C_out)
        x = x.permute(0, 2, 1)
        # x shape: (N, k/2, cnn_out_channels*2)
        
        # (output, (h_n, c_n))
        x, _ = self.lstm(x)
        # x shape: (N, k/2, lstm_hidden_size * 2)
        
        # We only take the output of the *last* time step for prediction
        x = x[:, -1, :] 
        # x shape: (N, lstm_hidden_size * 2)
        
        x = self.dropout(x)
        
        # Apply fully connected layer
        x = self.fc(x)
        # x final shape: (N, output_dim)
        return x

class CnnMlpModel(nn.Module):
    """
    A 1D CNN followed by an MLP (Fully Connected Layers).
    It takes a sequence, flattens the CNN output, and predicts a single vector.
    """
    def __init__(self, model_params):
        """
        Initializes the CnnMlpModel.
        
        Args:
            model_params (dict): A dictionary containing model parameters.
                - 'k' (int): Sequence length.
                - 'input_channels' (int): Number of input features (e.g., 1).
                - 'output_dim' (int): Number of output features (e.g., 4).
                - 'cnn_out_channels' (int): Output channels from the CNN block.
                - 'cnn_kernel_size' (int): Kernel size for CNN layers.
                - 'dropout_rate' (float): Dropout rate.
        """
        super().__init__()
        self.model_type = "cnn_mlp"
        
        # Load parameters
        self.k = model_params.get('k', 10)
        input_channels = model_params['input_channels']
        output_dim = model_params['output_dim']
        cnn_out_channels = model_params.get('cnn_out_channels', 64)
        cnn_kernel_size = model_params.get('cnn_kernel_size', 3)
        dropout_rate = model_params.get('dropout_rate', 0.3)
        
        # 1D CNN Layers
        self.conv1 = nn.Conv1d(
            in_channels=input_channels, 
            out_channels=cnn_out_channels, 
            kernel_size=cnn_kernel_size, 
            padding=cnn_kernel_size // 2
        )
        self.conv2 = nn.Conv1d(
            in_channels=cnn_out_channels, 
            out_channels=cnn_out_channels * 2, 
            kernel_size=cnn_kernel_size, 
            padding=cnn_kernel_size // 2
        )
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2) 
        # Shape after pool: (N, cnn_out_channels*2, k/2)
        
        # Flatten Layer
        self.flatten = nn.Flatten()
        
        # Calculate the flattened size after the pooling layer
        # (Batch, Channels, Length) -> (Batch, Channels * Length)
        # This calculation now correctly matches the forward pass (one pool)
        flattened_size = (cnn_out_channels * 2) * (self.k // 2)
        
        # MLP (Fully Connected) Layers
        self.fc1 = nn.Linear(flattened_size, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, output_dim)
        
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        # x input shape: (N, k, input_channels)
        
        # Permute for Conv1d: (N, L_in, C_in) -> (N, C_in, L_in)
        # This line was causing the error, x was 2D.
        # It should be 3D: (Batch_Size, k, input_channels)
        # The log confirms X_tensor is (N, 10, 1), so X_batch is (64, 10, 1).
        # This error indicates a potential local file mismatch.
        # This corrected code assumes the input x *is* 3D, as the log states.
        x = x.permute(0, 2, 1) # -> (N, input_channels, k)
        
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        
        # [FIX] Apply only one pool, as defined in __init__
        x = self.pool(x) # -> (N, cnn_out_channels*2, k/2)
        
        # Flatten the output from the CNN
        x = self.flatten(x) # -> (N, (cnn_out_channels*2) * (k/2))
        
        # Pass through MLP
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x) # Final prediction
        
        # x final shape: (N, output_dim)
        return x


def get_model(model_name, model_params):
    """
    Factory function to get a model instance by name.
    
    Args:
        model_name (str): The name of the model (e.g., 'cnn_lstm', 'cnn_mlp').
        model_params (dict): Dictionary of parameters to pass to the model's __init__.
        
    Returns:
        nn.Module: An instance of the requested model.
    """
    if model_name == 'cnn_lstm':
        return CnnLstmModel(model_params=model_params)
    elif model_name == 'cnn_mlp':
        return CnnMlpModel(model_params=model_params)
    # Add other models here
    # elif model_name == 'mlp':
    #     return SimpleMLPModel(model_params=model_params)
    else:
        raise ValueError(f"Unknown model name: {model_name}")

