from langchain_core.messages import HumanMessage, SystemMessage
from app.config import llm
from app.prompts import planner_prompt, architect_prompt, coder_system_prompt
from app.models import Plan, TaskPlan
from app.tools import write_file, read_file, list_files, run_cmd, get_current_directory

def run_planner(user_request: str) -> Plan:
    print(f"Planner: Processing request: {user_request}")
    prompt = planner_prompt(user_request)
    messages = [HumanMessage(content=prompt)]
    structured_llm = llm.with_structured_output(Plan)
    plan = structured_llm.invoke(messages)
    return plan

def run_architect(plan: Plan) -> TaskPlan:
    print(f"Architect: Creating task plan for: {plan.name}")
    # Convert plan to string for the prompt
    plan_str = plan.model_dump_json(indent=2)
    prompt = architect_prompt(plan_str)
    messages = [HumanMessage(content=prompt)]
    structured_llm = llm.with_structured_output(TaskPlan)
    task_plan = structured_llm.invoke(messages)
    return task_plan

def run_coder(task_description: str) -> str:
    print(f"Coder: Working on task: {task_description}")
    tools = [write_file, read_file, list_files, run_cmd, get_current_directory]
    llm_with_tools = llm.bind_tools(tools)
    
    messages = [
        SystemMessage(content=coder_system_prompt()),
        HumanMessage(content=f"Perform this task: {task_description}")
    ]
    
    # Simple loop for tool use (or we could use LangGraph's prebuilt agent, but let's keep it simple for now or let the workflow handle the loop)
    # Actually, for the Coder, since it might need multiple turns, it's better if this function returns the response 
    # and the workflow handles the loop if it's a tool call.
    # However, to keep it simple and robust, let's use a simple tool-calling loop here or just return the message 
    # and let LangGraph's `prebuilt.ToolNode` handle it?
    # The plan said "The Coder node might need to loop until all tasks are complete."
    # Let's make `run_coder` execute the task fully.
    
    # We will use a simple ReAct style loop or just invoke with tools.
    # Since we are using a powerful model, we can try to let it run.
    
    response = llm_with_tools.invoke(messages)
    messages.append(response)
    
    max_turns = 10
    for _ in range(max_turns):
        if not response.tool_calls:
            break
            
        # Execute tools
        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            tool_map = {t.name: t for t in tools}
            
            if tool_name in tool_map:
                print(f"  Executing {tool_name}...")
                try:
                    tool_result = tool_map[tool_name].invoke(tool_args)
                except Exception as e:
                    tool_result = f"Error: {e}"
                
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call["id"],
                    "content": str(tool_result)
                })
        
        # Get next response
        response = llm_with_tools.invoke(messages)
        messages.append(response)
        
    return "Task completed."
