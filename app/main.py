import sys
import os

# Add the parent directory to sys.path to allow imports from app
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.workflow import app
from app.tools import init_project_root

def main():
    if len(sys.argv) < 2:
        print("Usage: python app/main.py <user_request>")
        sys.exit(1)

    user_request = sys.argv[1]
    print(f"Starting Agent with request: {user_request}")
    
    init_project_root()
    
    initial_state = {
        "user_request": user_request,
        "plan": None,
        "task_plan": None,
        "current_task_index": 0
    }
    
    for output in app.stream(initial_state):
        for key, value in output.items():
            print(f"Finished node: {key}")
            # print(f"Output: {value}")

    print("Agent finished.")

if __name__ == "__main__":
    main()
