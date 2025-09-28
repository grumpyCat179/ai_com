import os
import re
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# --- 1. Configuration: Set the path to your log file ---
# IMPORTANT: The 'r' before the string is crucial. It creates a "raw string"
# and prevents the backslashes from being misinterpreted.
file_path = r"C:\Users\ayush\OneDrive\Desktop\New Text Document (2).txt"


# --- 2. Data Parsing Function ---
def parse_log_file(path):
    """
    Parses the training log file to extract update steps, rewards, and learning rates.
    """
    if not os.path.exists(path):
        print(f"Error: The file was not found at the specified path:\n{path}")
        print("Please make sure the file path is correct.")
        return None

    log_pattern = re.compile(r"Update #(\d+)\s*\|.*?Avg Reward: ([-\d.]+)\s*\|.*?LR: ([\d.e-]+)")
    
    data = []
    with open(path, 'r') as f:
        for line in f:
            match = log_pattern.search(line)
            if match:
                update_step = int(match.group(1))
                avg_reward = float(match.group(2))
                learning_rate = float(match.group(3))
                data.append([update_step, avg_reward, learning_rate])
    
    df = pd.DataFrame(data, columns=['Update', 'Avg Reward', 'LR'])
    return df

# --- 3. Plotting Function ---
def plot_training_metrics(df):
    """
    Generates and saves professional-quality plots for training metrics.
    """
    if df is None or df.empty:
        print("DataFrame is empty. Cannot generate plots.")
        return

    sns.set_theme(style="whitegrid")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 12), sharex=True)
    fig.suptitle('Codex Vecta Training Analysis', fontsize=20, y=0.95)

    # Plot 1: Average Reward
    sns.lineplot(ax=ax1, x='Update', y='Avg Reward', data=df, color='royalblue', linewidth=2)
    ax1.set_title('Average Reward per Update Step', fontsize=16)
    ax1.set_ylabel('Average Reward', fontsize=12)
    
    # Plot 2: Learning Rate
    sns.lineplot(ax=ax2, x='Update', y='LR', data=df, color='crimson', marker='.', markersize=4, linestyle='-')
    ax2.set_title('Learning Rate Schedule', fontsize=16)
    ax2.set_xlabel('Update Step', fontsize=12)
    ax2.set_ylabel('Learning Rate', fontsize=12)
    ax2.ticklabel_format(style='sci', axis='y', scilimits=(0,0))

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    # When running as a .py script, plt.show() will open an interactive window.
    print("Displaying plots... Close the plot window to end the script.")
    plt.show()


# --- 4. Main Execution ---
print("Parsing log file...")
training_data = parse_log_file(file_path)

if training_data is not None:
    print("Generating plots...")
    plot_training_metrics(training_data)
    print("Script finished.")