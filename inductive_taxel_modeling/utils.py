import logging
import logging.config  # Import logging configuration tools
import yaml          # Import YAML parser
import random
import os
import sys           # [FIX 1] Import sys module
import torch
import numpy as np

# Define the path to the logging config file relative to this utils.py file
# Assumes utils.py is in inductive_taxel_modeling/ and logging.yaml is in the parent dir
# [FIX] Removed the leading slash '/' before '../logging.yaml'
LOGGING_CONFIG_PATH = os.path.join(os.path.dirname(__file__), '../logging.yaml')

def setup_logger():
    """
    Sets up logging based on the logging.yaml configuration file.
    """
    # Check if the config file exists
    config_loaded = False # Flag to track if config was loaded
    if os.path.exists(LOGGING_CONFIG_PATH):
        try:
            # [FIX 2] Specify encoding='utf-8' for Windows compatibility
            with open(LOGGING_CONFIG_PATH, 'rt', encoding='utf-8') as f:
                config = yaml.safe_load(f.read())

            # --- Dynamically set the file handler's filename if needed ---
            # train.py will handle setting the correct filename for the run
            if 'handlers' in config and 'file' in config['handlers']:
                 # Set a default/temporary path in case setup_logger is called elsewhere
                 # Ensure the directory exists
                 temp_log_dir = os.path.join(os.path.dirname(__file__), '../reports/temp_setup')
                 os.makedirs(temp_log_dir, exist_ok=True)
                 # Make sure filename uses os.path.join for cross-platform compatibility
                 config['handlers']['file']['filename'] = os.path.join(temp_log_dir, 'setup.log')
                 # Add encoding if not present, useful for Windows
                 if 'encoding' not in config['handlers']['file']:
                     config['handlers']['file']['encoding'] = 'utf-8'
            # -----------------------------------------------------------

            logging.config.dictConfig(config)
            config_loaded = True # Mark config as loaded successfully
            # Use the correct logger name (with underscore)
            logger = logging.getLogger("inductive_taxel_modeling")
            # Avoid logging this message every time setup_logger is called initially
            # logger.info("Logging configured successfully from logging.yaml.")

        except Exception as e:
            # If YAML loading fails, print error and fallback
            print(f"ERROR: Failed to load logging config from {LOGGING_CONFIG_PATH}: {e}") # Use print as logger might fail
            print("WARNING: Falling back to basic logging config (INFO level to console).")
            # Fallback handled below

    # If config wasn't loaded (file not found or error during loading)
    if not config_loaded:
        if not os.path.exists(LOGGING_CONFIG_PATH):
             print(f"WARNING: Logging config file not found at {LOGGING_CONFIG_PATH}.") # Use print
        print("WARNING: Falling back to basic logging config (INFO level to console).") # Use print
        logging.basicConfig(
             level=logging.INFO,
             format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
             datefmt='%Y-%m-%d %H:%M:%S',
             # Force output to stdout, useful if basicConfig defaults change
             stream=sys.stdout
        )
        logger = logging.getLogger("inductive_taxel_modeling")

    # [FIX] Do NOT call setup_logger() globally here.
    # Let each script call it explicitly after imports.


def set_seed(seed):
    """
    Fixes random seeds for reproducibility.
    """
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # torch.backends.cudnn.deterministic = True
        # torch.backends.cudnn.benchmark = False

    # Get the logger (it should have been set up by the calling script)
    # Add a check in case setup_logger failed earlier
    try:
        logger = logging.getLogger("inductive_taxel_modeling")
        logger.info(f"Random seed set to {seed}")
    except Exception as e:
        print(f"Error getting logger in set_seed (logging might not be configured): {e}")


# [FIX] Removed the global setup_logger() call from the bottom of the file.
# setup_logger() should be called explicitly by train.py, predict.py etc.
# after all imports are done.
