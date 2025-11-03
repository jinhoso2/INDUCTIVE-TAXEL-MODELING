import pandas as pd
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from joblib import dump, load
import logging

# Get logger
logger = logging.getLogger("inductive_taxel_modeling")

def create_scalers(dataframe):
    """
    Creates and fits scalers based on the full dataset.
    
    Args:
        dataframe (pd.DataFrame): The full dataset, containing 'inductance'
                                  and 'sequence' columns.
    
    Returns:
        tuple: (input_scaler, output_scaler)
    """
    logger.info("Fitting scalers...")
    
    try:
        # 1. Fit Input Scaler (Inductance)
        # .explode() turns the list of k-length lists into k rows
        # .values.reshape(-1, 1) turns it into a 2D array for StandardScaler
        # This assumes input is 1-channel.
        all_inductances = dataframe['inductance'].explode().values.reshape(-1, 1)
        input_scaler = StandardScaler()
        input_scaler.fit(all_inductances)
        
        # 2. Fit Output Scaler (Position)
        # .explode() turns the list of (k, 4) lists into k rows of 4-item lists
        # np.stack(...) converts the column of lists into a 2D array (N*k, 4)
        all_positions = np.stack(dataframe['sequence'].explode().values)
        output_scaler = StandardScaler()
        output_scaler.fit(all_positions)
        
        logger.info("Scalers fitted successfully.")
        return input_scaler, output_scaler
        
    except Exception as e:
        logger.error(f"Error in create_scalers. Data might be malformed. Error: {e}", exc_info=True)
        # Re-raise the error to be caught by train.py
        raise

def get_scaled_data(dataframe, input_scaler, output_scaler, k):
    """
    Transforms the DataFrame into scaled X and y tensors for PyTorch.
    
    Args:
        dataframe (pd.DataFrame): The full dataset.
        input_scaler (StandardScaler): Fitted scaler for inductance.
        output_scaler (StandardScaler): Fitted scaler for position.
        k (int): Sequence length.
    
    Returns:
        tuple: (X_tensor, y_tensor)
    """
    logger.info("Transforming data into scaled tensors...")
    
    try:
        n_samples = len(dataframe)
        
        # 1. Prepare X (Input) Tensor
        # .explode() creates (N*k) rows.
        inductance_flat = dataframe['inductance'].explode().values
        # Scale the flat array
        inductance_flat_scaled = input_scaler.transform(inductance_flat.reshape(-1, 1))
        
        # Reshape back to (n_samples, k, 1) for the model
        # Shape: (N, k, 1)
        X_data = inductance_flat_scaled.reshape(n_samples, k, 1)
        
        # 2. Prepare y (Output) Tensor
        # .explode() creates (N*k) rows of 4-item lists
        # np.stack(...) converts this to an (N*k, 4) array
        position_flat = np.stack(dataframe['sequence'].explode().values)
        
        # Scale the flat array
        position_flat_scaled = output_scaler.transform(position_flat)
        
        # Reshape to (n_samples, k, 4) to get the sequence structure
        position_seq_scaled = position_flat_scaled.reshape(n_samples, k, -1) # Use -1 for flexibility
        
        # Select ONLY the last time step's data for y
        # This makes the task "Many-to-One"
        y_data = position_seq_scaled[:, -1, :]
        # y_data shape is now (n_samples, 4), matching the model's output
        
        # 3. Convert to PyTorch Tensors
        X_tensor = torch.tensor(X_data, dtype=torch.float32)
        y_tensor = torch.tensor(y_data, dtype=torch.float32)
        
        logger.info(f"Data transformed. X shape: {X_tensor.shape}, y shape: {y_tensor.shape}")
        
        return X_tensor, y_tensor

    except Exception as e:
        logger.error(f"Error in get_scaled_data. Data might be malformed. Error: {e}", exc_info=True)
        # Re-raise the error to be caught by train.py
        raise

if __name__ == "__main__":
    # This script is not intended to be run directly, but as a module.
    # You can add test code here if you want.
    logger = setup_logger() # This would fail if utils.py isn't imported
    logger.info("data_loader.py is a module and not intended to be run directly.")

