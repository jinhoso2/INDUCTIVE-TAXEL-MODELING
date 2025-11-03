import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import argparse
import logging
import sys

# 기본 로깅 설정
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', handlers=[
    logging.StreamHandler(sys.stdout)
])

def generate_plot(csv_path, output_path):
    """
    Loads a single predictions.csv file, generates a 2x2 comparison plot,
    and saves it to the output path.
    """
    try:
        df = pd.read_csv(csv_path)
        
        # --- [NEW] Select only the top 100 rows for plotting ---
        num_rows_to_plot = 2000
        original_row_count = len(df)
        
        if original_row_count > num_rows_to_plot:
            logging.info(f"Original data has {original_row_count} rows. Selecting first {num_rows_to_plot} for plotting.")
            df = df.head(num_rows_to_plot)
            
            # --- [ALTERNATIVE: Random Sample] ---
            # If you want a *random sample* of 100 rows (often a better representation):
            # df = df.sample(n=num_rows_to_plot, random_state=42) # random_state makes the plot reproducible
            # logging.info(f"Original data has {original_row_count} rows. Selecting a random sample of {num_rows_to_plot} for plotting.")
        # --- [END NEW] ---
            
        
        # Check if all required columns exist
        required_cols = [
            'pos_x_actual', 'pos_y_actual', 'pos_z_actual', 'theta_actual',
            'pos_x_pred', 'pos_y_pred', 'pos_z_pred', 'theta_pred'
        ]
        if not all(col in df.columns for col in required_cols):
            logging.warning(f"Skipping file: {csv_path} (Missing required columns.)")
            return

        # Set up the 2x2 subplot grid
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        # Include the file path in the title to clarify which Run this plot is from
        plot_title = f'Actual vs. Predicted Comparison (First {num_rows_to_plot} Samples)\n(Source: {os.path.relpath(csv_path)})'
        fig.suptitle(plot_title, fontsize=16)

        axes = axes.flatten() # Flatten the 2x2 array to 1D

        variables = [
            ('pos_x', 'Position X'),
            ('pos_y', 'Position Y'),
            ('pos_z', 'Position Z'),
            ('theta', 'Theta')
        ]

        for i, (var_stem, title) in enumerate(variables):
            ax = axes[i]
            actual_col = f'{var_stem}_actual'
            pred_col = f'{var_stem}_pred'
            
            # Draw the scatter plot
            sns.scatterplot(
                data=df,
                x=actual_col,
                y=pred_col,
                ax=ax,
                alpha=0.6,
                s=15, # Marker size
                label='Predictions'
            )
            
            # Draw the y=x (ideal prediction) line
            # Find the min/max of both axes to set the line range
            # [MODIFIED] Use .min() and .max() safely on the (now smaller) dataframe
            lims = [
                min(df[actual_col].min(), df[pred_col].min()),
                max(df[actual_col].max(), df[pred_col].max())
            ]
            
            # Add a buffer so points don't sit on the axis edge
            buffer = (lims[1] - lims[0]) * 0.05
            lims = [lims[0] - buffer, lims[1] + buffer]

            ax.plot(lims, lims, 'r--', label='Ideal (Actual = Predicted)')
            
            # Set the x and y axis limits to be the same
            ax.set_xlim(lims)
            ax.set_ylim(lims)
            
            # Set labels and title
            ax.set_title(title, fontsize=14)
            ax.set_xlabel('Actual Value', fontsize=12)
            ax.set_ylabel('Predicted Value', fontsize=12)
            ax.legend()
            ax.grid(True)

        plt.tight_layout(rect=[0, 0.03, 1, 0.95]) # Adjust layout for the suptitle
        plt.savefig(output_path)
        plt.close(fig) # Close the plot to free up memory
        logging.info(f"Plot saved successfully: {output_path}")

    except Exception as e:
        logging.error(f"Failed to generate plot for {csv_path}: {e}")

def find_and_plot_all(search_dir):
    """
    search_dir (검색 시작 디렉토리) 하위의 모든 'predictions.csv' 파일을 찾아
    generate_plot 함수를 호출합니다.
    """
    logging.info(f"'{search_dir}' 폴더에서 'predictions.csv' 파일 검색 시작...")
    found_count = 0
    
    # os.walk로 모든 하위 폴더를 재귀적으로 탐색
    for root, dirs, files in os.walk(search_dir):
        if 'predictions.csv' in files:
            found_count += 1
            csv_file_path = os.path.join(root, 'predictions.csv')
            # 출력 파일 경로: 입력 CSV와 동일한 폴더
            output_plot_path = os.path.join(root, 'predictions_comparison_plot.png')
            
            logging.info(f"파일 발견 ({found_count}): {csv_file_path}")
            generate_plot(csv_file_path, output_plot_path)
            
    if found_count == 0:
        logging.warning(f"'{search_dir}'에서 'predictions.csv' 파일을 찾지 못했습니다.")
    else:
        logging.info(f"검색 완료. 총 {found_count}개의 플롯을 처리했습니다.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Find all 'predictions.csv' files in a directory and generate comparison plots."
    )
    parser.add_argument(
        '--search-dir',
        type=str,
        default='./mlruns', # MLflow의 기본 로그 폴더를 기본값으로 설정
        help="검색을 시작할 상위 폴더 (예: ./mlruns 또는 ./reports)"
    )
    
    args = parser.parse_args()
    
    if not os.path.isdir(args.search_dir):
        logging.error(f"에러: '{args.search_dir}' 폴더를 찾을 수 없습니다. 경로를 확인하세요.")
        sys.exit(1)
        
    find_and_plot_all(args.search_dir)