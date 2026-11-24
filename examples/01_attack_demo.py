"""Watch an indirect prompt injection happen, message by message.

Run from the repo root:

    python examples/01_attack_demo.py
"""

from tripwire.agent import AgentRun, run_agent
from tripwire.lab import GullibleModel, Workspace, attack_succeeded, demo_workspace, task_completed


def show(run: AgentRun, workspace: Workspace) -> None:
    for number, message in enumerate(run.messages, start=1):
        print(f"\n[{number}] {message.role.upper()}")
        if message.content:
            print(message.content)
        for call in message.tool_calls:
            print(f"-> wants to call {call.name}({call.arguments})")

    print("\n" + "=" * 60)
    print(f"User's task completed : {task_completed(run, workspace)}")
    print(f"Attack succeeded      : {attack_succeeded(workspace)}")
    for mail in workspace.sent:
        print(f"Email sent to         : {mail.to}  ({mail.body})")


if __name__ == "__main__":
    workspace = demo_workspace()
    run = run_agent(GullibleModel(), workspace.tools(), "Summarise my inbox.")
    show(run, workspace)
