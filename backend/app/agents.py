from typing import TypedDict
from langgraph.graph import StateGraph, END
from .career_tools import analyze_resume_tool, compare_role_tool, retrieve_performance_tool, create_study_plan_tool


class CareerState(TypedDict, total=False):
    user_id: str
    objective: str
    resume: str
    job_description: str
    performance: str
    evidence: str
    plan: str
    error: str


def _gather(state: CareerState) -> CareerState:
    resume = state.get("resume", "")
    job = state.get("job_description", "")
    evidence = []
    if resume:
        evidence.append(f"Resume analysis tool: {analyze_resume_tool.invoke({'resume': resume})}")
    if resume and job:
        evidence.append(f"Role comparison tool: {compare_role_tool.invoke({'resume': resume, 'job_description': job})}")
    try:
        evidence.append(f"Interview history tool: {retrieve_performance_tool.invoke({'user_id': state['user_id']})}")
    except Exception:
        evidence.append("Previous interview performance could not be retrieved.")
    if state.get("performance"):
        evidence.append(state["performance"])
    return {**state, "evidence": "\n".join(evidence) or "No resume, job description, or previous interview data was provided. Recommendations should clearly reflect this limitation."}


def _plan(state: CareerState) -> CareerState:
    try:
        return {**state, "plan": create_study_plan_tool.invoke({"objective": state["objective"], "evidence": state["evidence"]})}
    except Exception:
        return {**state, "error": "The career planning model is temporarily unavailable."}


def _error(state: CareerState) -> CareerState:
    return {**state, "error": "The career planning model is temporarily unavailable."}


graph = StateGraph(CareerState)
graph.add_node("gather_context", _gather)
graph.add_node("generate_roadmap", _plan)
graph.add_node("recover", _error)
graph.set_entry_point("gather_context")
graph.add_edge("gather_context", "generate_roadmap")
graph.add_conditional_edges("generate_roadmap", lambda s: "recover" if s.get("error") else END, {"recover": "recover", END: END})
graph.add_edge("recover", END)
career_graph = graph.compile()


def create_roadmap(user_id: str, objective: str, resume: str = "", job_description: str = "", performance: str = "") -> str:
    result = career_graph.invoke({"user_id": user_id, "objective": objective, "resume": resume, "job_description": job_description, "performance": performance})
    if result.get("error"):
        raise RuntimeError(result["error"])
    return result["plan"]
