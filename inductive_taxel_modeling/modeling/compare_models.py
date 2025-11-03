import yaml
import argparse
import os
import pandas as pd
import numpy as np
import mlflow
import mlflow.artifacts
import logging
import matplotlib.pyplot as plt
import tempfile
import shutil
import glob
from mlflow.client import MlflowClient
import time

# Import project-specific modules
from inductive_taxel_modeling.utils import setup_logger

# Setup logger
setup_logger()
logger = logging.getLogger("inductive_taxel_modeling")

def cleanup_mlflow_temp_folders():
    """
    Force-deletes any 'tmp...' folders in the user's temp directory
    that might be locked by previous MLflow runs or Windows processes.
    """
    try:
        temp_dir = tempfile.gettempdir()
        mlflow_temp_folders = glob.glob(os.path.join(temp_dir, "tmp*"))
        
        if not mlflow_temp_folders:
            logger.debug("No old MLflow temp folders found to clean up.")
            return

        logger.warning(f"Attempting to force-delete {len(mlflow_temp_folders)} old temp directories...")
        deleted_count = 0
        for folder in mlflow_temp_folders:
            if os.path.isdir(folder):
                try:
                    shutil.rmtree(folder, ignore_errors=True)
                    deleted_count += 1
                except Exception:
                    pass
        
        if deleted_count > 0:
            logger.info(f"Successfully deleted {deleted_count} old temp directories.")

    except Exception as e:
        logger.error(f"Error during temp folder cleanup: {e}", exc_info=True)


def load_prediction_csv(run_id, base_output_dir="reports"):
    """
    [NEW METHOD]
    Loads the 'predictions.csv' artifact from an MLflow run.
    Uses retry logic to handle file locks from antivirus.
    """
    logger.info(f"Loading prediction.csv for Run ID: {run_id}")
    client = MlflowClient()
    
    local_download_dir = os.path.abspath(os.path.join(base_output_dir, "temp_artifacts", run_id))
    
    # Retry parameters
    MAX_RETRIES = 10
    RETRY_DELAY = 1.0 # 1 second

    try:
        if os.path.exists(local_download_dir):
            shutil.rmtree(local_download_dir, ignore_errors=True)
        os.makedirs(local_download_dir, exist_ok=True)
        
        # Download *only* the predictions.csv and config.yaml
        logger.debug(f"Downloading predictions.csv for {run_id} to {local_download_dir}")
        
        # [RETRY ADDED] Download predictions.csv
        pred_path_local = None
        for attempt in range(MAX_RETRIES):
            try:
                pred_path_local = client.download_artifacts(run_id, "predictions.csv", local_download_dir)
                logger.debug(f"Downloaded predictions.csv to {pred_path_local}")
                break
            except Exception as e:
                if attempt < MAX_RETRIES - 1:
                    logger.warning(f"Attempt {attempt+1}/{MAX_RETRIES}: Failed to download predictions.csv ({e}). Retrying in {RETRY_DELAY}s...")
                    time.sleep(RETRY_DELAY)
                else:
                    logger.error(f"Failed to download predictions.csv after {MAX_RETRIES} attempts.")
                    raise e
        
        # [RETRY ADDED] Download config.yaml
        config_path_local = None
        for attempt in range(MAX_RETRIES):
            try:
                config_path_local = client.download_artifacts(run_id, "config.yaml", local_download_dir)
                logger.debug(f"Downloaded config.yaml to {config_path_local}")
                break
            except Exception as e:
                if attempt < MAX_RETRIES - 1:
                    logger.warning(f"Attempt {attempt+1}/{MAX_RETRIES}: Failed to download config.yaml ({e}). Retrying in {RETRY_DELAY}s...")
                    time.sleep(RETRY_DELAY)
                else:
                    logger.error(f"Failed to download config.yaml after {MAX_RETRIES} attempts.")
                    raise e

        if pred_path_local is None or config_path_local is None:
            raise Exception("Failed to download necessary artifacts.")

        # --- Load predictions.csv with retry logic ---
        df = None
        for attempt in range(MAX_RETRIES):
            try:
                df = pd.read_csv(pred_path_local)
                logger.debug(f"predictions.csv loaded from local copy: {pred_path_local}")
                break # Success
            except (PermissionError, pd.errors.EmptyDataError, OSError) as e:
                if attempt < MAX_RETRIES - 1:
                    logger.warning(f"Attempt {attempt+1}/{MAX_RETRIES}: Permission denied/error on {pred_path_local}. Retrying in {RETRY_DELAY}s...")
                    time.sleep(RETRY_DELAY)
                else:
                    logger.error(f"Failed to load predictions.csv after {MAX_RETRIES} attempts.")
                    raise e
        
        # --- Load config.yaml with retry logic ---
        cfg = None
        for attempt in range(MAX_RETRIES):
            try:
                with open(config_path_local, 'r', encoding='utf-8') as f:
                    cfg = yaml.safe_load(f)
                logger.debug(f"Config loaded from local copy: {config_path_local}")
                break # Success
            except PermissionError as e:
                if attempt < MAX_RETRIES - 1:
                    logger.warning(f"Attempt {attempt+1}/{MAX_RETRIES}: Permission denied on {config_path_local}. Retrying in {RETRY_DELAY}s...")
                    time.sleep(RETRY_DELAY)
                else:
                    logger.error(f"Failed to load config after {MAX_RETRIES} attempts.")
                    raise e
        
        run_name = cfg.get('run_name', run_id)
        
        # Clean up
        shutil.rmtree(local_download_dir, ignore_errors=True)
        return df, run_name

    except Exception as e:
        logger.error(f"Failed to load artifacts for Run ID {run_id}: {e}", exc_info=True)
        if os.path.exists(local_download_dir):
            shutil.rmtree(local_download_dir, ignore_errors=True)
        raise

def compare_models(run_ids, n_samples=100, output_dir="reports"):
    """
    Compares models by loading their saved predictions.csv from MLflow
    and saves scatter plots to PNG files.
    """
    
    # --- Load all prediction DataFrames ---
    loaded_predictions = {} # Will store {run_name: dataframe}
    headers = []

    for i, run_id in enumerate(run_ids):
        df, run_name = load_prediction_csv(run_id, output_dir)
        if df is None: # Check if loading failed
            continue
            
        loaded_predictions[run_name] = df
        
        if i == 0:
            # Infer headers from the first CSV
            actual_cols = [col for col in df.columns if col.endswith('_actual')]
            headers = [col.replace('_actual', '') for col in actual_cols]
            logger.info(f"Comparing dimensions: {headers}")

    if not loaded_predictions:
        logger.error("No prediction data could be loaded. Exiting.")
        return

    # --- Plotting with Matplotlib ---
    os.makedirs(output_dir, exist_ok=True)
    logger.info("Generating plots...")

    for header in headers:
        plt.figure(figsize=(10, 10))
        
        actual_col = f"{header}_actual"
        
        # Get min/max for the y=x line
        all_vals = []
        for df in loaded_predictions.values():
            if actual_col in df.columns:
                all_vals.append(df[actual_col])
        
        if not all_vals:
            logger.warning(f"Skipping plot for {header}, no actual data found.")
            plt.close()
            continue
            
        all_vals_flat = np.concatenate(all_vals)
        if all_vals_flat.size == 0:
            logger.warning(f"Skipping plot for {header}, no data.")
            plt.close()
            continue

        min_val = np.min(all_vals_flat)
        max_val = np.max(all_vals_flat)
        
        # Plot perfect fit line
        plt.plot([min_val, max_val], [min_val, max_val], 'k--', label='Perfect Fit (y=x)')
        
        # Plot scatter for each model
        for run_name, df in loaded_predictions.items():
            pred_col = f"{header}_pred"
            if actual_col in df.columns and pred_col in df.columns:
                
                # Sample the data if n_samples is set
                if n_samples > 0 and n_samples < len(df):
                    plot_df = df.sample(n=n_samples, random_state=42) # Use fixed seed for consistent plots
                else:
                    plot_df = df # Use all data
                
                actual = plot_df[actual_col]
                pred = plot_df[pred_col]
                plt.scatter(actual, pred, label=run_name, alpha=0.5, s=10) # s=10 for smaller dots
        
        plt.title(f'{header.upper()}: Actual vs. Predicted', fontsize=16)
        plt.xlabel('Actual Value (Un-scaled)', fontsize=12)
        plt.ylabel('Predicted Value (Un-scaled)', fontsize=12)
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.gca().set_aspect('equal', adjustable='box') # Make axes equal
        plt.tight_layout()
        
        # Save plot
        plot_save_path = os.path.join(output_dir, f"{header}_comparison.png")
        plt.savefig(plot_save_path)
        plt.close() # Close figure to free memory
        
        logger.info(f"Saved comparison plot to: {plot_save_path}")

if __name__ == "__main__":
    # Call cleanup *before* doing anything else
    cleanup_mlflow_temp_folders()

    parser = argparse.ArgumentParser(description="Compare trained MLflow models from their predictions.csv and save plots.")
    parser.add_argument(
        '--run_ids', 
        type=str, 
        nargs='+', # This accepts one or more arguments
        required=True, 
        help='MLflow Run IDs to compare (separated by space).'
    )
    parser.add_argument(
        '--samples', 
        type=int, 
        default=100, 
        help='Number of validation samples to plot. Set to -1 to use all.'
    )
    
    args = parser.parse_args()
    
    compare_models(args.run_ids, args.samples)

