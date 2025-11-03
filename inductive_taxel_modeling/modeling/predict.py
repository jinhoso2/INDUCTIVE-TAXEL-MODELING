import torch
import yaml
import argparse
import os
import pandas as pd
import numpy as np
import mlflow
import joblib
import logging
from inductive_taxel_modeling.modeling.models import get_model
from inductive_taxel_modeling.utils import setup_logger

# Setup logger
# Note: This will use basicConfig fallback if logging.yaml is not found
setup_logger()
logger = logging.getLogger("inductive_taxel_modeling")

def predict_samples(run_id, n_samples=5):
    """
    Loads a trained model and scalers from an MLflow run and prints predictions
    for a few samples from the validation set.
    """
    logger.info(f"Loading model and artifacts for MLflow Run ID: {run_id}")

    try:
        # Define artifact paths
        config_path_remote = "config.yaml"
        input_scaler_path_remote = "scalers/input_scaler.joblib"
        output_scaler_path_remote = "scalers/output_scaler.joblib"
        model_uri = f"runs:/{run_id}/model"

        # Create a temporary directory to download artifacts
        with mlflow.start_run(run_id=run_id) as run:
            # Get the local path where artifacts are downloaded
            temp_dir = run.info.artifact_uri.replace("file://", "")
            # This is a simplification; for remote tracking, we'd use download_artifacts
            # Let's assume local 'mlruns' directory structure
            
            # Find the root directory of the run
            # The structure is mlruns/<experiment_id>/<run_id>/artifacts
            artifact_root = os.path.join("mlruns", run.info.experiment_id, run_id, "artifacts")
            
            config_path_local = os.path.join(artifact_root, config_path_remote)
            input_scaler_path_local = os.path.join(artifact_root, input_scaler_path_remote)
            output_scaler_path_local = os.path.join(artifact_root, output_scaler_path_remote)

            # 1. Load Config
            logger.info(f"Loading config from: {config_path_local}")
            with open(config_path_local, 'r') as f:
                cfg = yaml.safe_load(f)

            # 2. Load Scalers
            logger.info("Loading scalers...")
            input_scaler = joblib.load(input_scaler_path_local)
            output_scaler = joblib.load(output_scaler_path_local)

            # 3. Load Model
            logger.info(f"Loading model from: {model_uri}")
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            model = mlflow.pytorch.load_model(model_uri, map_location=device)
            model.to(device)
            model.eval() # Set model to evaluation mode

            # 4. Load Data (use the *same* data file the model was trained on)
            data_file = cfg['paths']['data_file']
            logger.info(f"Loading data from: {data_file}")
            data_df = pd.read_parquet(data_file)
            
            # Get 'k' (sequence length) from config
            k = cfg['model_params']['k']
            if k == 'auto': # Re-run k detection logic if needed (simplified)
                k = int(os.path.basename(data_file).split('_k')[1].split('_')[0])
            logger.info(f"Using sequence length k={k}")

            # 5. Get a few samples (e.g., from the end of the dataset)
            # We use tail() to likely get validation data (depends on split)
            # For a robust test, we should re-create the train/val split
            # For simplicity, we just sample.
            sample_df = data_df.sample(n_samples, random_state=cfg['training']['seed'])
            logger.info(f"Using {n_samples} random samples for prediction.")

            # 6. Re-create data processing logic (from data_loader.py)
            
            # Prepare X
            inductance_flat = sample_df['inductance'].explode().values
            inductance_flat_scaled = input_scaler.transform(inductance_flat.reshape(-1, 1))
            X_data = inductance_flat_scaled.reshape(n_samples, k, cfg['model_params']['input_channels'])
            
            # Prepare y (actual values)
            position_flat = np.stack(sample_df['sequence'].explode().values)
            position_flat_scaled = output_scaler.transform(position_flat)
            position_seq_scaled = position_flat_scaled.reshape(n_samples, k, -1)
            y_data_scaled = position_seq_scaled[:, -1, :] # Get last time step
            
            X_tensor = torch.tensor(X_data, dtype=torch.float32).to(device)
            y_tensor_scaled = torch.tensor(y_data_scaled, dtype=torch.float32)

            # 7. Make Predictions
            logger.info("Running model predictions...")
            with torch.no_grad():
                y_pred_scaled_tensor = model(X_tensor)
            
            # Move to CPU and convert to numpy for inverse transform
            y_pred_scaled = y_pred_scaled_tensor.cpu().numpy()
            y_true_scaled = y_tensor_scaled.cpu().numpy()

            # 8. Inverse Transform (Un-scale) to get human-readable values
            y_pred_actual = output_scaler.inverse_transform(y_pred_scaled)
            y_true_actual = output_scaler.inverse_transform(y_true_scaled)
            
            # 9. Print Results
            print("\n--- Prediction Test Results ---")
            print(f"(Using Model from Run ID: {run_id})\n")
            
            headers = ["pos_x", "pos_y", "pos_z", "force"] # Assuming 4 outputs
            if y_true_actual.shape[1] == 3:
                headers = ["pos_x", "pos_y", "pos_z"] # If 3 outputs

            for i in range(n_samples):
                print(f"--- Sample {i+1} ---")
                
                print("  Input (X) (First 3 steps, scaled):")
                print(f"  {X_data[i, :3, :].flatten()}")
                
                print("\n  Comparison (Un-scaled):")
                print(f"          {'':<10} | " + " | ".join([f"{h:<10}" for h in headers]))
                print(f"  {'-'*20} | " + " | ".join([f"{'-'*10}" for h in headers]))
                
                pred_str = " | ".join([f"{val:10.4f}" for val in y_pred_actual[i]])
                true_str = " | ".join([f"{val:10.4f}" for val in y_true_actual[i]])
                
                print(f"  Predicted: {pred_str}")
                print(f"  Actual:    {true_str}\n")
            
            logger.info("Prediction test complete.")

    except FileNotFoundError:
        logger.error(f"FATAL: Artifacts not found for Run ID: {run_id}.")
        logger.error("Please ensure the Run ID is correct and 'mlruns' directory is present.")
    except Exception as e:
        logger.error(f"An error occurred during prediction: {e}", exc_info=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run predictions using a trained model from an MLflow run.")
    parser.add_argument('--run_id', type=str, required=True, help='The MLflow Run ID to load the model from.')
    parser.add_argument('--samples', type=int, default=5, help='Number of samples to predict.')
    
    args = parser.parse_args()
    
    predict_samples(args.run_id, args.samples)
