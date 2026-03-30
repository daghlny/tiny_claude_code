from langchain.agents import create_agent
from langchain.tools import tool, ToolRuntime
from langchain_deepseek import ChatDeepSeek
from langchain_core.load import dumps as lc_dumps
from dataclasses import dataclass
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core import messages
import subprocess
from pathlib import Path

# tools

@tool
def shell_cmd(cmd: str) -> str:
    """Run a shell command and return the output. This tool is dangerous, so use it carefully."""
    dangerous = ["rm -rf /", "sudo", "shutdown", "reboot", "> /dev/"]
    workdir = Path.cwd()
    if any(d in cmd for d in dangerous):
        return "Error: Dangerous command blocked"
    try:
        r = subprocess.run(cmd, shell=True, cwd=workdir,
                           capture_output=True, text=True, timeout=120)
        out = (r.stdout + r.stderr).strip()
        return out[:50000] if out else "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: Timeout (120s)"

@dataclass 
class CodeContext:
    pwd: str

def system_prompt():
    return """You are a coding agent. Help user to fix problems, use tools if necessfully."""

def tools():
    return [shell_cmd]

def tiny_agent(is_thinking=False):
    model_name = 'deepseek-chat'
    if is_thinking:
        model_name = 'deepseek-reasoner'
    ds_model = ChatDeepSeek(model=model_name, temperature=0.1, )
    print(f"Model: {ds_model.model_name}")
    agent = create_agent(
        model=ds_model,
        tools=tools(),
        system_prompt=system_prompt(),
        context_schema=CodeContext,
        checkpointer=InMemorySaver(),)
    print(f"Agent is ready")
    return agent

def agent_loop(agent, query, is_debug=False):
    processing_type = "text" # "text", "tool_call", "tool_result", "thinking"
    def switch_process(new, prefix=""):
        nonlocal processing_type
        if processing_type != new:
            processing_type = new
            if prefix != "":
                prefix += ":"
            print(f"\n{prefix} ", end="")

    #langchain has messages reducer, so it's ok
    for chunk, meta in agent.stream(
        {
            "messages": query, 
            "context": CodeContext(pwd=str(Path.cwd()))
        },
        config = {"configurable": {"thread_id": "1"}},
        stream_mode="messages",
        version="v2", 
    ):
        if isinstance(chunk, messages.AIMessageChunk):
            if 'reasoning_content' in chunk.additional_kwargs and len(chunk.additional_kwargs['reasoning_content']) > 0:
                switch_process("thinking", "Thinking")
                print(f"{chunk.additional_kwargs['reasoning_content']}", end="")
            if chunk.content != "" :
                switch_process("text")
                print(f"{chunk.content}", end="")
            if len(chunk.tool_call_chunks) > 0:
                tc = chunk.tool_call_chunks[0]
                switch_process("tool_call", f"Tool")
                if tc["name"] != "" and tc["name"] is not None:
                    print(f"({tc["name"]}): ", end="") 
                if tc["args"] != "":
                    print(f"{tc['args']}", end="")
        elif isinstance(chunk, messages.ToolMessage):
            switch_process("tool_result", "")
            print(f"⎿ Done!")
        elif not is_debug:
            print(f"{chunk}\n{type(chunk)}\n")

        if is_debug:
            print(f"{chunk}\n{type(chunk)}\n")
    return 

if __name__ == "__main__":
    print(f"--- TINY CLAUDE CODE ---")
    a = tiny_agent(True)
    print(f"------------------------")
    while True:
        userMsg = []
        try:
            query = input("\nYour Question: ")
        except (EOFError, KeyboardInterrupt):
            break
        if query.strip().lower() in ("q", "exit", "", "quit"):
            break
        userMsg.append({"role": "user", "content": query})
        agent_loop(a, userMsg, is_debug=False)