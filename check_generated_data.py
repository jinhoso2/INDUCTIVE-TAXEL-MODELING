import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # Required for 3D projection
import argparse
import os
import sys

def validate_data_3d(file_path, num_trajectories):
    """
    Loads trajectory data from a Parquet file and visualizes the
    XYZ paths in a 3D plot.
    """
    
    # 1. Check if the file exists
    if not os.path.exists(file_path):
        print(f"Error: File not found at {file_path}")
        print("Please check the 'data_file' path in your config or the --file argument.")
        sys.exit(1)

    # 2. Load the Parquet file
    try:
        df = pd.read_parquet(file_path)
        print(f"Success: Loaded {len(df)} total trajectories from {file_path}.")
    except Exception as e:
        print(f"Error reading Parquet file: {e}")
        print("Please ensure 'pyarrow' is installed: pip install pyarrow")
        sys.exit(1)

    # 3. Select the number of samples to visualize
    if num_trajectories > len(df) or num_trajectories == -1:
        num_trajectories = len(df)
        print(f"Plotting all {num_trajectories} trajectories...")
    else:
        print(f"Plotting the first {num_trajectories} trajectories...")
        
    df_sample = df.head(num_trajectories)

    # 4. Set up the 3D plot
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    plot_count = 0

    # 5. Loop over each row (trajectory) and plot it
    for index, row in df_sample.iterrows():
        try:
            trajectory_list = row['sequence']
            
            # [FIX] Manually validate the data structure instead of relying on np.array()
            # Check if it's a list, tuple, or numpy array
            if not isinstance(trajectory_list, (list, tuple, np.ndarray)):
                print(f"Warning: Skipping row {index}. Data is not a list-like structure (found {type(trajectory_list)}).")
                continue
                
            # Check length
            if len(trajectory_list) != 10:
                print(f"Warning: Skipping row {index}. Data is not a 10-item list/tuple (length is {len(trajectory_list)}).")
                continue

            x, y, z = [], [], []
            valid_trajectory = True
            
            for step in trajectory_list:
                # Check if each step is a list/tuple/array of length 4
                if not isinstance(step, (list, tuple, np.ndarray)) or len(step) != 4:
                    print(f"Warning: Skipping row {index}. Inner step is not a 4-item list/tuple (found {type(step)} with len {len(step)}).")
                    valid_trajectory = False
                    break
                
                # Extract XYZ (first 3 elements)
                x.append(step[0])
                y.append(step[1])
                z.append(step[2])
            
            if valid_trajectory:
                # Plot the 10 points as a connected line in 3D space
                ax.plot(x, y, z, marker='.', markersize=2, alpha=0.3)
                plot_count += 1

        except Exception as e:
            # Catch any other unexpected errors
            print(f"Error processing trajectory in row {index}: {e}")

    # 6. Style the plot
    ax.set_xlabel('X Position')
    ax.set_ylabel('Y Position')
    ax.set_zlabel('Z Position')
    ax.set_title(f'3D Trajectory Visualization ({plot_count} / {num_trajectories} Samples Plotted, XYZ Only)')
    plt.grid(True)
    
    # 7. Show the plot (does not save the file)
    if plot_count > 0:
        print(f"Opening visualization window... (Plotted {plot_count} valid trajectories)")
        plt.show()
    else:
        print("Error: No valid trajectories with shape (10, 4) were found to plot.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="3D Trajectory Visualization for Data Validation.")
    
    # Default path assumes script is run from the project ROOT folder
    default_file_path = os.path.join('data', 'processed', 'gp_sequences_k10_n10k.parquet')
    
    parser.add_argument(
        '--file', 
        type=str, 
        default=default_file_path, 
        help='Input Parquet file path.'
    )
    parser.add_argument(
        '--num', 
        type=int, 
        default=100, 
        help='Number of trajectories (rows) to visualize (e.g., 2000). Use -1 for all.'
    )
    
    args = parser.parse_args()
    
    # Check for required libraries
    try:
        from mpl_toolkits.mplot3d import Axes3D
    except ImportError:
        print("Error: 'matplotlib' is required for 3D plotting.")
        print("Please install it: pip install matplotlib")
        sys.exit(1)
    
    try:
        import pyarrow
    except ImportError:
        print("Error: 'pyarrow' is required for reading Parquet files.")
        print("Please install it: pip install pyarrow")
        sys.exit(1)
        
    try:
        import pandas
    except ImportError:
        print("Error: 'pandas' is required.")
        print("Please install it: pip install pandas")
        sys.exit(1)

    validate_data_3d(args.file, args.num)