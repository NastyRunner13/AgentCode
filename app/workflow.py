from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, END
from app.models import Plan, TaskPlan
from app.agents import run_planner, run_architect, run_coder

class GraphState(TypedDict):
    user_request: str
    plan: Plan
    task_plan: TaskPlan
    current_task_index: int

def planner_node(state: GraphState):
    user_request = state["user_request"]
    plan = run_planner(user_request)
    return {"plan": plan}

def architect_node(state: GraphState):
    plan = state["plan"]
    task_plan = run_architect(plan)
    return {"task_plan": task_plan, "current_task_index": 0}

def coder_node(state: GraphState):
    task_plan = state["task_plan"]
    current_index = state["current_task_index"]
    
    if current_index < len(task_plan.implementation_steps):
        task = task_plan.implementation_steps[current_index]
        run_coder(task.task_description)
        return {"current_task_index": current_index + 1}
    else:
        return {}

def should_continue(state: GraphState):
    task_plan = state["task_plan"]
    current_index = state["current_task_index"]
    
    if current_index < len(task_plan.implementation_steps):
        return "coder"
    else:
        return END

workflow = StateGraph(GraphState)

workflow.add_node("planner", planner_node)
workflow.add_node("architect", architect_node)
workflow.add_node("coder", coder_node)

workflow.set_entry_point("planner")

workflow.add_edge("planner", "architect")
workflow.add_edge("architect", "coder")

workflow.add_conditional_edges(
    "coder",
    should_continue,
    {
        "coder": "coder",
        END: END
    }
)

app = workflow.compile()
