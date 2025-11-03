# (Original file: 4D_analyzer.py)
# This script scans raw data directories, processes them,
# and combines them into a single interim parquet file.
import pandas as pd
import numpy as np
import argparse
import os
import glob
import logging
import re  # <-- [FIX 1] Import re (regular expressions)

# (Add all other imports from 4D_analyzer.py here)
# import matplotlib.pyplot as plt
# from mpl_toolkits.mplot3d import Axes3D

# Import setup_logger from our package's utils module
try:
    # This works when run as a module (python -m ...)
    from inductive_taxel_modeling.utils import setup_logger
except ImportError:
    # Fallback for running script directly (not recommended)
    import sys
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
    from inductive_taxel_modeling.utils import setup_logger

# ==============================================================================
# [FIX 2] Copied ALL helper functions from 4D_analyzer.py
# (print statements have been converted to logger.info/debug)
# ==============================================================================
STABLE_CORE_RATIO = 0.5
DERIVATIVE_THRESHOLD = 0.001
MAX_MEDIAN_DIFF_TO_MERGE = 0.00015
DEFAULT_PARAMS = {
    'xyrange': 2, 'xyseg': 7,
    'zrange': 1.5, 'zseg': 7,
    'thrange': 36, 'thseg': 18,
    'z_index': 1
}

def find_all_candidate_regions(data, derivative_flat_threshold, min_len):
    if data is None or data.empty: return []
    derivative = data.diff()
    is_flat = derivative.abs() < derivative_flat_threshold
    blocks = (is_flat.astype(int).diff() != 0).astype(int).cumsum()
    regions = []
    for block_id in blocks.unique():
        region = data[blocks == block_id]
        if len(region) >= min_len and is_flat[region.index[0]]:
            regions.append(region)
    return regions

def merge_regions(regions, max_median_diff):
    if not regions: return []
    merged_regions = [regions[0]]
    for next_region in regions[1:]:
        last_region = merged_regions[-1]
        if abs(last_region.median() - next_region.median()) < max_median_diff:
            merged_regions[-1] = pd.concat([last_region, next_region])
        else:
            merged_regions.append(next_region)
    return merged_regions

def get_stable_core_median(region, core_ratio):
    core_len = int(len(region) * core_ratio)
    start = (len(region) - core_len) // 2
    end = start + core_len
    core_region = region.iloc[start:end]
    return core_region.median()

def get_params_from_csv_path(csv_path):
    params = DEFAULT_PARAMS.copy()
    filename = os.path.basename(csv_path)
    
    # [FIX] Changed Regex to match actual filenames like "..._z1.csv"
    # We assume x_index and y_index are 0 for this file format.
    match = re.search(r'_z(\d+)\.csv$', filename)
    if match:
        params['x_index'] = 0  # Assuming x_index is 0
        params['y_index'] = 0  # Assuming y_index is 0
        params['z_index'] = int(match.group(1)) # z_index from filename
        
        half_seg_x = (params['xyseg'] - 1) / 2
        half_seg_y = (params['xyseg'] - 1) / 2
        half_seg_z = (params['zseg'] - 1) / 2

        params['x'] = (params['x_index'] - half_seg_x) * params['xyrange'] / half_seg_x if half_seg_x != 0 else 0
        params['y'] = (params['y_index'] - half_seg_y) * params['xyrange'] / half_seg_y if half_seg_y != 0 else 0
        params['z'] = (params['z_index'] - half_seg_z) * params['zrange'] / half_seg_z if half_seg_z != 0 else 0
    else:
        # Fallback or error if pattern doesn't match
        logger = logging.getLogger("inductive_taxel_modeling")
        logger.warning(f"Could not parse params from filename: {filename}")
        return None
        
    return params

def process_and_plot_file(csv_path, th_value, channel_name='data_ch2'):
    """
    (This is the REAL function from 4D_analyzer.py)
    Loads a single CSV, processes it, and returns a DataFrame.
    """
    logger = logging.getLogger("inductive_taxel_modeling")
    logger.debug(f"Processing file: {csv_path} with theta={th_value}")

    params = get_params_from_csv_path(csv_path)
    if params is None:
        return None

    try:
        df = pd.read_csv(csv_path, header=None, names=['timestamp', 'data_ch1', 'data_ch2', 'data_ch3', 'data_ch4'], skiprows=1)
    except Exception as e:
        logger.error(f"Failed to read CSV {csv_path}: {e}")
        return None
        
    if channel_name not in df.columns:
        logger.warning(f"Channel '{channel_name}' not found in {csv_path}. Skipping.")
        return None
        
    data = df[channel_name]
    min_len = len(data) * 0.1  # 10%
    
    candidate_regions = find_all_candidate_regions(data, DERIVATIVE_THRESHOLD, min_len)
    merged_regions = merge_regions(candidate_regions, MAX_MEDIAN_DIFF_TO_MERGE)
    
    if not merged_regions:
        logger.warning(f"No stable regions found in {csv_path}. Skipping.")
        return None

    # Get the median of the largest stable region
    largest_region = max(merged_regions, key=len)
    final_median = get_stable_core_median(largest_region, STABLE_CORE_RATIO)

    # Return a DataFrame row
    result = {
        'x': params['x'],
        'y': params['y'],
        'z': params['z'],
        'theta': th_value,
        'L': final_median
    }
    return pd.DataFrame([result])


def main(raw_data_dir, output_interim_file):
    """
    Scans raw data directories specified by input_dir, processes all
    found CSVs, and saves them into a single combined parquet file.
    """
    # Get the logger instance (which was set up by setup_logger())
    logger = logging.getLogger("inductive_taxel_modeling")
    all_dataframes = []
    
    logger.info(f"Scanning raw data in: {raw_data_dir}")

    # Find all subfolders matching the pattern (e.g., ..._r-15_xyseg7)
    theta_folders = glob.glob(os.path.join(raw_data_dir, "*_xyseg*"))
    if not theta_folders:
        logger.warning(f"No subfolders found in {raw_data_dir}. Check --input_dir path.")
        return

    for th_folder_path in sorted(theta_folders):
        th_folder_name = os.path.basename(th_folder_path)
        
        # [FIX 3] This logic is now real and requires `import re`
        th_match = re.search(r'r(-?\d+)_xyseg', th_folder_name)
        if not th_match:
            logger.warning(f"Could not parse theta from folder '{th_folder_name}', skipping.")
            continue
        th_value = float(th_match.group(1))

        logger.info(f"Processing Theta = {th_value} from folder '{th_folder_name}'")

        evm_folder_path = os.path.join(th_folder_path, 'evm')
        if not os.path.isdir(evm_folder_path):
            logger.warning(f"  -> 'evm' subfolder not found in '{th_folder_path}', skipping.")
            continue

        # [FIX] Changed glob pattern to find the actual files
        csv_files = glob.glob(os.path.join(evm_folder_path, '*_z*.csv'))
        
        if not csv_files:
            logger.warning(f"  -> No matching CSV files (e.g., '..._z1.csv') found in '{evm_folder_path}'.")
        for csv_path in sorted(csv_files):
            try:
                # This function is now the REAL function from 4D_analyzer.py
                df_processed = process_and_plot_file(csv_path, th_value)
                if df_processed is not None:
                    all_dataframes.append(df_processed)
            except Exception as e:
                # Log the full traceback for debugging
                logger.error(f"!!! FAILED to process '{csv_path}': {e}", exc_info=True)
            
    if not all_dataframes:
        # This log message is now an error, as it means something went wrong.
        logger.error("No data was successfully processed. Aborting. Check file paths and content.")
        return

    # Combine all processed dataframes
    final_df = pd.concat(all_dataframes, ignore_index=True)
    
    # Save to interim parquet file
    # Ensure the output directory exists
    os.makedirs(os.path.dirname(output_interim_file), exist_ok=True)
    final_df.to_parquet(output_interim_file, index=False)
    logger.info(f"Combined interim data saved successfully to: {output_interim_file}")
    logger.info(f"Total points processed: {len(final_df)}")

if __name__ == '__main__':
    # This allows running the script from the project root using:
    # python -m inductive_taxel_modeling.data.make_combined_data --input_dir ...
    
    # Setup the logger at the very beginning
    setup_logger() 
    
    parser = argparse.ArgumentParser(description="Combine raw 4D data into one file.")
    parser.add_argument('--input_dir', type=str, required=True,
                        help="Directory containing the raw experiment folders (e.g., data/raw/20250820_...)")
    parser.add_argument('--output_file', type=str, required=True,
                        help="Path to save the combined interim parquet file (e.g., data/interim/combined.parquet)")
    args = parser.parse_args()
    
    # Use the correct package name with underscore
    # (This is just a double-check, setup_logger should handle this)
    logger = logging.getLogger("inductive_taxel_modeling")
    
    main(args.input_dir, args.output_file)



