import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
from torch.utils.tensorboard import SummaryWriter
import pandas as pd
import numpy as np
import yaml
import argparse
import os
import sys
import logging
import logging.config # Needed if dynamically setting file handler path
import mlflow
import tempfile
from joblib import dump
import re

# Use absolute imports for our package
from inductive_taxel_modeling.data.data_loader import create_scalers, get_scaled_data
from inductive_taxel_modeling.modeling.models import get_model
from inductive_taxel_modeling.utils import setup_logger, set_seed

# Call setup_logger early to configure logging based on YAML
setup_logger()
logger = logging.getLogger("inductive_taxel_modeling")

def train_model(model, train_loader, val_loader, cfg, log_dir, output_dir, writer): # [MODIFIED] Pass writer
    """
    Main training loop for the model.
    Includes MLflow and TensorBoard logging.
    Saves the best model locally during training.
    """
    device = cfg['training']['device']
    epochs = cfg['training']['epochs']
    patience = cfg.get('training', {}).get('patience', 20) # Get patience
    
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=cfg['training']['learning_rate'])

    # [REMOVED] Writer is now created in main()
    # tb_log_dir = os.path.join(log_dir, "tensorboard")
    # writer = SummaryWriter(log_dir=tb_log_dir)

    best_val_loss = float('inf')
    best_model_path = os.path.join(output_dir, "best_model.pth") # Path for temporary best model
    patience_counter = 0

    logger.info(f"Starting training for {epochs} epochs on device: {device}")
    logger.info(f"Early stopping enabled with patience: {patience}")

    model.to(device)

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)

            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * X_batch.size(0)

        avg_train_loss = train_loss / len(train_loader.dataset)

        # Validation loop
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                val_loss += loss.item() * X_batch.size(0)

        avg_val_loss = val_loss / len(val_loader.dataset)

        # Log to TensorBoard
        writer.add_scalar('Loss/train', avg_train_loss, epoch)
        writer.add_scalar('Loss/validation', avg_val_loss, epoch)

        # Log metrics to MLflow
        mlflow.log_metric('train_loss', avg_train_loss, step=epoch)
        mlflow.log_metric('val_loss', avg_val_loss, step=epoch)

        # Save the best model locally if validation loss improves
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0 # Reset patience
            try:
                torch.save(model.state_dict(), best_model_path)
                logger.debug(f"Epoch {epoch+1}: New best model saved locally with val_loss: {best_val_loss:.6f}")
            except Exception as e:
                logger.error(f"Error saving best model locally at epoch {epoch+1}: {e}")
        else:
            patience_counter += 1
        
        # Log info every 10 epochs or first/last
        if (epoch + 1) % 10 == 0 or epoch == 0 or (epoch + 1) == epochs:
            logger.info(
                f"Epoch [{epoch+1}/{epochs}], "
                f"Train Loss: {avg_train_loss:.6f}, "
                f"Val Loss: {avg_val_loss:.6f}, "
                f"Patience: {patience_counter}/{patience}"
            )

        # Check for early stopping
        if patience_counter >= patience:
            logger.info(f"Early stopping triggered at epoch {epoch+1} as validation loss did not improve for {patience} epochs.")
            break # Exit training loop

    # [REMOVED] Writer is closed in main()
    # writer.close() 
    logger.info("Training complete.")
    return best_val_loss # Return the best validation loss achieved

def setup_run_logging(log_dir):
    """
    Dynamically configures the file handler path for the current run.
    Assumes setup_logger() has already loaded the base config from YAML.
    """
    try:
        # Ensure the target directory for the run exists
        os.makedirs(log_dir, exist_ok=True)
        log_file_path = os.path.join(log_dir, 'output.log')

        # Find the root logger for our package
        pkg_logger = logging.getLogger("inductive_taxel_modeling")

        # Find and update the file handler
        file_handler_found = False
        for handler in pkg_logger.handlers:
            if isinstance(handler, logging.FileHandler):
                # Close the old handler (important on Windows)
                handler.close()
                # Create a new handler with the correct path
                new_handler = logging.FileHandler(log_file_path, encoding='utf8')
                new_handler.setFormatter(handler.formatter)
                new_handler.setLevel(handler.level)
                # Remove the old handler and add the new one
                pkg_logger.removeHandler(handler)
                pkg_logger.addHandler(new_handler)
                file_handler_found = True
                logger.info(f"Log file path updated to: {log_file_path}")
                break # Assume only one file handler

        if not file_handler_found:
             logger.warning("Could not find FileHandler to update path. File logs might go to default location.")

    except Exception as e:
        logger.error(f"Error configuring file logging path: {e}")

def save_predictions_to_csv(model, loader, output_scaler, device, file_path):
    """
    Generates predictions on the (validation) loader and saves
    un-scaled actual vs. predicted values to a CSV.
    """
    logger.info(f"Generating predictions for {file_path}...")
    model.to(device)
    model.eval()
    
    all_y_true_scaled = []
    all_y_pred_scaled = []

    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            
            y_pred = model(X_batch)
            
            all_y_true_scaled.append(y_batch.cpu().numpy())
            all_y_pred_scaled.append(y_pred.cpu().numpy())

    # Concatenate all batches
    y_true_scaled = np.concatenate(all_y_true_scaled, axis=0)
    y_pred_scaled = np.concatenate(all_y_pred_scaled, axis=0)

    # Inverse Transform (Un-scale)
    y_true_actual = output_scaler.inverse_transform(y_true_scaled)
    y_pred_actual = output_scaler.inverse_transform(y_pred_scaled)
    
    # Get headers
    output_dim = y_true_actual.shape[1]
    # [FIX] Changed 'force' to 'theta'
    base_headers = ["pos_x", "pos_y", "pos_z", "theta"]
    if output_dim == 3:
        headers = ["pos_x", "pos_y", "pos_z"]
    elif output_dim != 4:
        headers = [f"dim_{i}" for i in range(output_dim)]
    else:
        headers = base_headers
        
    actual_cols = [f"{h}_actual" for h in headers]
    pred_cols = [f"{h}_pred" for h in headers]
    
    # Create DataFrames
    df_actual = pd.DataFrame(y_true_actual, columns=actual_cols)
    df_pred = pd.DataFrame(y_pred_actual, columns=pred_cols)
    
    df_combined = pd.concat([df_actual, df_pred], axis=1)
    
    # Save to CSV
    df_combined.to_csv(file_path, index=False)
    logger.info(f"Predictions successfully saved to {file_path}")
    

def main(config_path):
    # --- 1. Load Configuration ---
    try:
        # [NEW] Use config_path to auto-generate run_name if not specified
        if not os.path.exists(config_path):
            logger.critical(f"FATAL ERROR: Config file not found at {config_path}")
            return
            
        with open(config_path, 'r', encoding='utf-8') as f:
            cfg = yaml.safe_load(f.read())
            
        # [NEW] Auto-generate run_name from config filename
        if cfg.get('run_name') is None or cfg.get('run_name') == 'auto':
            # e.g., "config/cnn_lstm_v1.yaml" -> "cnn_lstm_v1"
            config_filename = os.path.basename(config_path)
            auto_run_name = os.path.splitext(config_filename)[0]
            cfg['run_name'] = auto_run_name
            logger.info(f"No 'run_name' specified in config. Auto-generated run_name: {auto_run_name}")

    except Exception as e:
        logger.critical(f"FATAL ERROR loading config file: {e}", exc_info=True)
        return

    # --- 2. Setup Project Level Logging (Done by setup_logger at import) ---
    # Now set the specific log file path for this run
    run_name = cfg.get('run_name', 'unnamed_run')
    log_dir = os.path.join("reports", run_name)
    setup_run_logging(log_dir) # Configure file handler path

    # Set random seed
    try:
        set_seed(cfg['training']['seed'])
    except KeyError:
        logger.warning("Seed not found in config, using default randomness.")
    except Exception as e:
        logger.error(f"Error setting seed: {e}")
        # Continue without setting seed if it fails

    # --- 3. Auto-detect k from filename (or use config) ---
    k_value = cfg.get('model_params', {}).get('k', 'auto') # Safe access
    if isinstance(k_value, str) and k_value.lower() == 'auto':
        logger.info("Parameter 'k' set to 'auto'. Detecting from filename...")
        data_file_path = cfg.get('paths', {}).get('data_file', '')
        if not data_file_path:
             logger.critical("FATAL ERROR: 'paths.data_file' not specified in config.")
             return

        match = re.search(r'_k(\d+)[_\.]', data_file_path)
        if match:
            extracted_k = int(match.group(1))
            # Ensure model_params exists before assigning
            if 'model_params' not in cfg: cfg['model_params'] = {}
            cfg['model_params']['k'] = extracted_k
            logger.info(f"Successfully detected k = {extracted_k} from filename.")
        else:
            logger.error(f"Could not auto-detect 'k' from filename: {data_file_path}")
            logger.error("Filename must contain '_k<number>_' (e.g., '..._k10_n10k.parquet')")
            logger.error("Please set 'k' manually in the config file or check the data file's naming convention.")
            sys.exit(1)
    else:
        try:
            # Ensure model_params exists before assigning
            if 'model_params' not in cfg: cfg['model_params'] = {}
            # Ensure k is an integer
            cfg['model_params']['k'] = int(k_value)
            logger.info(f"Using sequence length k = {cfg['model_params']['k']}")
        except (ValueError, TypeError):
             logger.critical(f"FATAL ERROR: Invalid value for 'k' in config: {k_value}. Must be 'auto' or an integer.")
             return


    # --- 4. Setup MLflow ---
    try:
        mlflow.set_tracking_uri("mlruns")
        mlflow.set_experiment(cfg.get('experiment_name', 'DefaultExperiment'))
    except Exception as e:
        logger.error(f"Error setting up MLflow tracking URI or experiment: {e}")
        # Decide if this is fatal. Maybe MLflow is optional? For now, continue.

    # Start MLflow run
    run_context = mlflow.start_run(run_name=run_name)
    with run_context as run:
        run_id = run.info.run_id
        logger.info(f"Starting new MLflow run: {run_name} (Run ID: {run_id})")

        # Log config parameters safely
        mlflow.log_params(cfg.get('model_params', {}))
        mlflow.log_params(cfg.get('training', {}))
        mlflow.log_param('data_file', cfg.get('paths', {}).get('data_file', 'N/A'))
        mlflow.log_param('config_file_path', config_path) # Log which config was used


        # --- 5. Load Data ---
        try:
            data_file = cfg.get('paths', {}).get('data_file')
            if not data_file:
                 raise FileNotFoundError("Data file path not specified in config.")
            logger.info(f"Loading data from {data_file}...")
            data_df = pd.read_parquet(data_file)
            logger.info(f"Loaded data. Total samples: {len(data_df)}")
        except FileNotFoundError:
            logger.critical(f"FATAL ERROR: Data file not found: {data_file}")
            sys.exit(1)
        except Exception as e:
            logger.critical(f"FATAL ERROR loading data: {e}", exc_info=True)
            sys.exit(1)

        # Sample data if debug_sample_size is set
        debug_size = cfg.get('training', {}).get('debug_sample_size', -1)
        if debug_size > 0 and debug_size < len(data_df):
            logger.info(f"DEBUG MODE: Sampling data down to {debug_size} rows.")
            # [FIX] Use .sample() not .head() to get a representative sample
            data_df = data_df.sample(n=debug_size, random_state=cfg['training']['seed'])
            logger.info(f"Sampled data size: {len(data_df)}")

        k = cfg['model_params']['k'] # Already validated as int


        # --- 6. Create Scalers and Datasets ---
        output_dir = cfg.get('paths', {}).get('output_dir', 'models/temp')
        # Use run-specific output dir
        output_dir = os.path.join(output_dir, run_name)
        os.makedirs(output_dir, exist_ok=True)
        
        scaler_paths = {
            'input': os.path.join(output_dir, 'input_scaler.joblib'),
            'output': os.path.join(output_dir, 'output_scaler.joblib')
        }

        try:
            logger.info("Creating scalers...")
            input_scaler, output_scaler = create_scalers(data_df)
            dump(input_scaler, scaler_paths['input'])
            dump(output_scaler, scaler_paths['output'])
            logger.info(f"Scalers created and saved temporarily to {output_dir}")

            logger.info("Getting scaled data...")
            X, y = get_scaled_data(data_df, input_scaler, output_scaler, k)

        except Exception as e:
            logger.critical(f"FATAL ERROR during data scaling: {e}", exc_info=True)
            sys.exit(1)

        # Create PyTorch datasets
        dataset = TensorDataset(X, y)

        # Split data
        test_split_ratio = cfg.get('training', {}).get('test_split_ratio', 0.2)
        n_total = len(dataset)
        n_test = int(n_total * test_split_ratio)
        n_train = n_total - n_test

        if n_train <= 0 or n_test <= 0:
            logger.critical(f"FATAL ERROR: Data size ({n_total}) too small for split ratio {test_split_ratio}.")
            sys.exit(1)

        train_dataset, val_dataset = random_split(dataset, [n_train, n_test])
        logger.info(f"Created {n_train} training samples and {n_test} validation samples.")

        # Create DataLoaders
        batch_size = cfg.get('training', {}).get('batch_size', 64)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0) # Set num_workers=0 for debugging
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

        # --- 7. Initialize Model and Device ---
        device_cfg = cfg.get('training', {}).get('device', 'auto')
        if device_cfg == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            device = device_cfg
        # Update config in memory (won't save to file)
        if 'training' not in cfg: cfg['training'] = {}
        cfg['training']['device'] = device

        logger.info(f"Using device: {device}")

        try:
            model = get_model(cfg.get('model_type', 'cnn_lstm'), cfg.get('model_params', {}))
        except Exception as e:
            logger.critical(f"FATAL ERROR initializing model: {e}", exc_info=True)
            sys.exit(1)

        # [NEW] Initialize TensorBoard writer
        tb_log_dir = os.path.join(log_dir, "tensorboard")
        writer = SummaryWriter(log_dir=tb_log_dir)

        # --- [NEW] Log Model Graph to TensorBoard ---
        logger.info("Logging model graph to TensorBoard...")
        try:
            # Get a single batch from the validation loader
            X_sample, y_sample = next(iter(val_loader))
            X_sample = X_sample.to(device)

            model.to(device)
            
            # Add the graph
            writer.add_graph(model, X_sample)
            logger.info("Model graph successfully logged.")
        except Exception as e:
            logger.warning(f"Could not log model graph: {e}")

        # --- 8. Run Training ---
        best_val_loss = float('inf')
        training_successful = False
        try:
            best_val_loss = train_model(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                cfg=cfg,
                log_dir=log_dir, # Pass the run-specific log directory
                output_dir=output_dir, # Pass the temporary output directory
                writer=writer # [MODIFIED] Pass writer to train_model
            )
            training_successful = True # Mark training as completed normally

        except KeyboardInterrupt:
            logger.warning("Training interrupted by user (Ctrl+C).")
            # The best model saved so far will be logged in finally block

        except Exception as e:
            logger.error(f"An error occurred during training: {e}", exc_info=True)
            # Log error to MLflow as a tag
            mlflow.set_tag("training_error", str(e))

        finally:
            # Close the writer
            if writer:
                writer.close()
                
            # --- 9. Log Artifacts to MLflow ---
            logger.info("Logging model artifacts to MLflow...")

            best_model_path_local = os.path.join(output_dir, "best_model.pth")
            if os.path.exists(best_model_path_local):
                try:
                    # Reload the best model state to ensure we log the correct one
                    # Use map_location to handle CPU/GPU differences if needed
                    map_location = torch.device('cpu') # Log model in CPU state for broader compatibility
                    model.load_state_dict(torch.load(best_model_path_local, map_location=map_location)) #, weights_only=True))
                    model.to(map_location) # Ensure model is on CPU before logging

                    # Log as a PyTorch model
                    # Use 'model' as the artifact path name for consistency
                    mlflow.pytorch.log_model(model, artifact_path="model")
                    logger.info("Logged best model as 'model' artifact to MLflow.")

                    # Log the raw .pth file as a backup artifact
                    mlflow.log_artifact(best_model_path_local, artifact_path="best_model_pth")

                    # [MODIFIED] Save predictions.csv and log it
                    try:
                        # Define path in the *local* reports dir, not the temp output dir
                        pred_csv_path = os.path.join(log_dir, "predictions.csv")
                        # Use the val_loader and output_scaler we already have
                        # [MODIFIED] Pass correct device
                        save_predictions_to_csv(model, val_loader, output_scaler, device, pred_csv_path)
                        # Log this CSV to MLflow
                        mlflow.log_artifact(pred_csv_path, artifact_path="predictions.csv")
                        logger.info("Logged predictions.csv to MLflow.")
                    except Exception as e:
                        logger.error(f"Failed to save or log predictions.csv: {e}", exc_info=True)

                except Exception as e:
                    logger.error(f"Error loading/logging best model state dict: {e}", exc_info=True)
                finally:
                     # Clean up local best model file
                     if os.path.exists(best_model_path_local):
                         try:
                             os.remove(best_model_path_local)
                         except OSError as e:
                             logger.warning(f"Could not delete temporary model file {best_model_path_local}: {e}")
            elif training_successful:
                 logger.warning("Training finished but no best_model.pth found locally. Logging artifacts may be incomplete.")
            else:
                 # If training failed or was interrupted early, model file might not exist
                 logger.warning("No best_model.pth found locally (possibly due to early interruption or error).")


            # Log scalers
            try:
                if os.path.exists(scaler_paths['input']):
                    mlflow.log_artifact(scaler_paths['input'], artifact_path="scalers/input_scaler.joblib")
                if os.path.exists(scaler_paths['output']):
                    mlflow.log_artifact(scaler_paths['output'], artifact_path="scalers/output_scaler.joblib")
                logger.info("Logged scalers to MLflow under 'scalers/' artifact path.")
            except Exception as e:
                 logger.error(f"Error logging scalers: {e}", exc_info=True)
            finally:
                # Clean up local scaler files
                if os.path.exists(scaler_paths['input']):
                    try: os.remove(scaler_paths['input'])
                    except OSError as e: logger.warning(f"Could not delete temporary scaler file {scaler_paths['input']}: {e}")
                if os.path.exists(scaler_paths['output']):
                    try: os.remove(scaler_paths['output'])
                    except OSError as e: logger.warning(f"Could not delete temporary scaler file {scaler_paths['output']}: {e}")


            # Log TensorBoard logs
            tb_dir = os.path.join(log_dir, "tensorboard")
            if os.path.isdir(tb_dir):
                try:
                    mlflow.log_artifacts(tb_dir, artifact_path="tensorboard_logs")
                    logger.info("Logged TensorBoard logs to MLflow.")
                except Exception as e:
                     logger.error(f"Error logging TensorBoard logs: {e}", exc_info=True)

            # Log the config file itself
            try:
                mlflow.log_artifact(config_path, artifact_path="config.yaml")
                logger.info("Logged config file to MLflow.")
            except Exception as e:
                logger.error(f"Error logging config file: {e}", exc_info=True)

            # Log final best validation loss
            if best_val_loss != float('inf'):
                mlflow.log_metric('best_val_loss', best_val_loss)
            else:
                 logger.warning("Best validation loss was not updated during training.")

            logger.info(f"Run finished. Check MLflow UI for Run ID: {run_id}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a sequence-to-sequence model using PyTorch, logging with MLflow and TensorBoard.")
    parser.add_argument('--config', type=str, required=True, help='Path to the configuration YAML file (e.g., config/cnn_lstm_v1.yaml)')
    args = parser.parse_args()
    main(args.config)

