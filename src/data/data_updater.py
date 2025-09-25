import os
import requests
import hashlib
import json
from datetime import datetime

def get_file_hash(filepath):
    """Get MD5 hash of a file"""
    if not os.path.exists(filepath):
        return None
    
    with open(filepath, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()

def download_file(url, filepath):
    """Download file from URL to local path with timeout"""
    headers = {'User-Agent': 'Mozilla/5.0 (compatible)'}
    response = requests.get(url, stream=True, timeout=30, headers=headers)
    response.raise_for_status()
    
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    with open(filepath, 'wb') as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)

def load_update_log(log_path):
    """Load or create update log"""
    if os.path.exists(log_path):
        with open(log_path, 'r') as f:
            return json.load(f)
    return {}

def save_update_log(log_path, log_data):
    """Save update log"""
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, 'w') as f:
        json.dump(log_data, f, indent=2)

def check_and_update_data(data_path="data/raw/", log_path="data/logs/update_log.json"):
    """
    Check for data updates and download if needed
    Returns: True if any data was updated, False if no updates
    """
    # Known working URLs
    urls = {
        "LFB Incident data from 2018 onwards.csv": "https://data.london.gov.uk/download/e26c8de5-3cdc-40e7-af62-1cabefa00038/f5066d66-c7a3-415f-9629-026fbda61822/LFB%20Incident%20data%20from%202018%20onwards.csv",
        "LFB Mobilisation data from 2025.csv": "https://data.london.gov.uk/download/c9a13535-f519-4a34-be92-99f5e90ff945/7d5b4e2f-3ddb-48b9-8a4d-bf86bdf6a4ef/LFB%20Mobilisation%20data%20from%202025.csv"
    }
    
    log_data = load_update_log(log_path)
    current_time = datetime.now().isoformat()
    any_updated = False
    
    for filename, url in urls.items():
        filepath = os.path.join(data_path, filename)
        temp_filepath = filepath + ".tmp"
        
        print(f"Checking {filename}...")
        
        # Check if file exists
        if not os.path.exists(filepath):
            print(f"  File doesn't exist - downloading...")
            try:
                download_file(url, filepath)
                new_hash = get_file_hash(filepath)
                any_updated = True
                
                log_data[filename] = {
                    "last_updated": current_time,
                    "last_checked": current_time,
                    "hash": new_hash,
                    "status": "downloaded"
                }
                print(f"  Downloaded: {filename}")
                
            except Exception as e:
                print(f"  Error downloading {filename}: {e}")
                log_data[filename] = {
                    "last_checked": current_time,
                    "status": "error",
                    "error": str(e)
                }
            continue
        
        # File exists - check if it changed
        try:
            old_hash = get_file_hash(filepath)
            download_file(url, temp_filepath)
            new_hash = get_file_hash(temp_filepath)
            
            if old_hash != new_hash:
                # Hash changed - replace file
                os.rename(temp_filepath, filepath)
                any_updated = True
                
                log_data[filename] = {
                    "last_updated": current_time,
                    "last_checked": current_time,
                    "hash": new_hash,
                    "status": "updated"
                }
                print(f"  Updated: {filename}")
                
            else:
                # Hash same - remove temp file
                os.remove(temp_filepath)
                
                # Update only timestamp
                if filename in log_data:
                    log_data[filename]["last_checked"] = current_time
                    log_data[filename]["status"] = "no_change"
                else:
                    log_data[filename] = {
                        "last_updated": current_time,
                        "last_checked": current_time,
                        "hash": old_hash,
                        "status": "existing"
                    }
                print(f"  No change: {filename}")
                
        except Exception as e:
            print(f"  Error checking {filename}: {e}")
            if os.path.exists(temp_filepath):
                os.remove(temp_filepath)
            
            log_data[filename] = {
                "last_checked": current_time,
                "status": "error",
                "error": str(e)
            }
    
    # Always save log with timestamps
    save_update_log(log_path, log_data)
    
    print(f"\nUpdate check completed. {'Data updated.' if any_updated else 'No updates found.'}")
    return any_updated

def get_update_status(log_path="data/logs/update_log.json"):
    """Get summary of last update check"""
    log_data = load_update_log(log_path)
    
    if not log_data:
        return "No update log found"
    
    summary = []
    for filename, info in log_data.items():
        last_checked = info.get('last_checked', 'Never')
        last_updated = info.get('last_updated', 'Never')
        status = info.get('status', 'Unknown')
        summary.append(f"{filename}:")
        summary.append(f"  Status: {status}")
        summary.append(f"  Last checked: {last_checked}")
        summary.append(f"  Last updated: {last_updated}")
        summary.append("")
    
    return "\n".join(summary)

if __name__ == "__main__":
    # Test function
    updated = check_and_update_data()
    print("UPDATE STATUS:")
    print(get_update_status())