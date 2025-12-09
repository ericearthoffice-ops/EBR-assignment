
import glob
import re
import pandas as pd
import os

def parse_log_file(log_path):
    # Normalize method name from filename (remove _output, _training, etc)
    filename = os.path.basename(log_path)
    if 'baseline' in filename: method = 'baseline'
    elif 'macenko' in filename: method = 'macenko'
    elif 'reinhard' in filename: method = 'reinhard'
    elif 'vahadane' in filename: method = 'vahadane'
    else: method = filename.replace('.log', '')
    
    logs = []
    current_epoch = None
    
    with open(log_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        
    for line in lines:
        epoch_match = re.search(r'Epoch (\d+)/(\d+)', line)
        if epoch_match:
            current_epoch = int(epoch_match.group(1))
            
        if "Epoch" in line and "Summary:" in line:
            pass
            
        if "Train Loss:" in line:
            try:
                train_loss = float(re.search(r'Train Loss: ([\d.]+)', line).group(1))
                train_acc = float(re.search(r'Train Acc: ([\d.]+)%', line).group(1))
                
                row = {
                    'Source_File': filename,
                    'Method': method,
                    'Epoch': current_epoch,
                    'Train_Loss': train_loss,
                    'Train_Acc': train_acc
                }
                # Initialize optional fields
                row['Val_Acc'] = None
                row['Val_F1'] = None
                row['Val_Kappa'] = None
                row['Epoch_Time_Min'] = None
                logs.append(row)
            except: pass
            
        # Update the last added row (current epoch summary)
        if logs and logs[-1]['Epoch'] == current_epoch:
            if "Val Acc:" in line:
                try:
                    logs[-1]['Val_Acc'] = float(re.search(r'Val Acc: ([\d.]+)%', line).group(1))
                    logs[-1]['Val_F1'] = float(re.search(r'Val F1: ([\d.]+)', line).group(1))
                except: pass
                
            if "Val Kappa:" in line:
                 try:
                    logs[-1]['Val_Kappa'] = float(re.search(r'Val Kappa: ([\d.]+)', line).group(1))
                 except: pass
                 
            if "Epoch time:" in line:
                try:
                    logs[-1]['Epoch_Time_Min'] = float(re.search(r'Epoch time: ([\d.]+)', line).group(1))
                except: pass

    return logs

all_logs = []
# Match all .log files
log_files = glob.glob('d:/Visual Studio 2022/EBR assignment/color-norm-research/*.log')

for log_file in log_files:
    print(f"Parsing {log_file}...")
    try:
        parsed = parse_log_file(log_file)
        all_logs.extend(parsed)
    except Exception as e:
        print(f"Error parsing {log_file}: {e}")

if all_logs:
    df = pd.DataFrame(all_logs)
    # Sort by Method and Epoch
    df.sort_values(by=['Method', 'Epoch'], inplace=True)
    output_path = r'C:\Users\k\.gemini\antigravity\brain\c050a82d-23a0-481c-9dae-2321a1003053\detailed_experiment_logs.csv'
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df)} rows to {output_path}")
else:
    print("No logs found or parsed.")
