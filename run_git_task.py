import subprocess
import os

def execute_git_commands():
    output_path = r"d:\AI-Powered Predictive Maintenance & Vehicle Health Monitoring System\git_output.txt"
    try:
        cwd = r"d:\AI-Powered Predictive Maintenance & Vehicle Health Monitoring System"
        
        # 1. Initialize Git if not done
        res_init = subprocess.run(["git", "init"], capture_output=True, text=True, cwd=cwd)
        
        # 2. Configure safe directory just in case
        subprocess.run(["git", "config", "--global", "--add", "safe.directory", cwd], capture_output=True, text=True, cwd=cwd)
        
        # 3. Setup remote
        subprocess.run(["git", "remote", "remove", "origin"], capture_output=True, text=True, cwd=cwd)
        res_remote = subprocess.run(["git", "remote", "add", "origin", "https://github.com/rohitraj1106/AI-Powered-Predictive-Maintenance-Vehicle-Health-Monitoring-System.git"], capture_output=True, text=True, cwd=cwd)
        
        # 4. Add files
        res_add = subprocess.run(["git", "add", "."], capture_output=True, text=True, cwd=cwd)
        
        # 5. Commit
        res_commit = subprocess.run(["git", "commit", "-m", "Initial commit of AI-Powered Predictive Maintenance & Vehicle Health Monitoring System"], capture_output=True, text=True, cwd=cwd)
        
        # 6. Set branch
        res_branch = subprocess.run(["git", "branch", "-M", "main"], capture_output=True, text=True, cwd=cwd)
        
        # 7. Push with force to override remote-created files (like default README/LICENSE)
        res_push = subprocess.run(["git", "push", "-f", "-u", "origin", "main"], capture_output=True, text=True, cwd=cwd, timeout=45)
        
        result_text = f"""--- GIT EXECUTION RESULTS ---
Init:
STDOUT: {res_init.stdout}
STDERR: {res_init.stderr}

Remote:
STDOUT: {res_remote.stdout}
STDERR: {res_remote.stderr}

Add:
STDOUT: {res_add.stdout}
STDERR: {res_add.stderr}

Commit:
STDOUT: {res_commit.stdout}
STDERR: {res_commit.stderr}

Branch:
STDOUT: {res_branch.stdout}
STDERR: {res_branch.stderr}

Push:
STDOUT: {res_push.stdout}
STDERR: {res_push.stderr}
"""
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(result_text)
            
    except Exception as e:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(f"Error executing git: {str(e)}")

# Execute it when imported
execute_git_commands()
