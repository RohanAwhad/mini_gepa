import json
import operator
from typing import Annotated, TypedDict, Any, Literal, Dict

from langchain_core.runnables import RunnableConfig
from langchain_core.messages import AnyMessage, AIMessage, ToolMessage, SystemMessage, HumanMessage
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph

# tau bench funcs
from tau_bench.envs.base import consistent_hash, to_hashable
from tau_bench.envs.retail.data import load_data as load_tau_bench_retail_data
from tau_bench.envs.retail.tools import ALL_TOOLS
from tau_bench.envs.retail.wiki import WIKI

# Use surgical adapter chat model
import adapter_model
from user_agent import GPT4UserSimulator

# Simple robust tau-bench integration
import logging

logger = logging.getLogger(__name__)


class AgentState(TypedDict, total=False):
  messages: Annotated[list[AnyMessage], add_messages]
  data: Annotated[Dict[str, Any], operator.or_]


# ===
# Helper functions
# ===

def get_data_hash(data) -> str: return consistent_hash(to_hashable(data))

def _convert_to_openai_tool_calls(tool_calls: list) -> list[dict]:
  return [{
      "type": "function",
      "id": tool_call["id"],
      "function": {
          "name": tool_call["name"],
          "arguments": json.dumps(tool_call["args"], ensure_ascii=False),
      },
  } for tool_call in tool_calls]


def convert_to_openai_messages(messages_list):
  ret = []
  for msg in messages_list:
    if msg.type == 'system': ret.append(dict(role='system', content=msg.content))
    elif msg.type == 'human': ret.append(dict(role='user', content=msg.content))
    elif msg.type == 'tool': ret.append(dict(role='tool', tool_call_id=msg.tool_call_id, content=msg.content))
    elif msg.type == 'ai':
      ret.append(
        dict(
          role='assistant',
          content=msg.content,
          tool_calls=_convert_to_openai_tool_calls(msg.tool_calls),
          metadata={
            "primary_response": msg.response_metadata['primary_response'],
            "refiner_output": msg.response_metadata['refiner_output'],
          },
        )
      )
  return ret


# ===
# Langgraph Functions
# ===
async def call_user_simulator(state: AgentState, config: RunnableConfig):
  """Call the user simulator to generate the next user message."""
  user_simulator = config["configurable"]["user_simulator"]
  last_message = state["messages"][-1]
  if last_message.type == "ai":
    try:
      user_response = await user_simulator.step(last_message.content)
      return {"messages": [HumanMessage(content=user_response)]}
    except Exception as e:
      logger.exception(e)
      return {"messages": [HumanMessage(content="###STOP###")]}
  return {"messages": [HumanMessage(content="###STOP###")]}


async def call_model(state: AgentState, config: RunnableConfig):
  chat_completion_req = adapter_model.ChatCompletionRequest(
    refiner_system_prompt=config['configurable']['refiner_system_prompt'],
    messages=convert_to_openai_messages(state['messages']),
    tools=config['configurable']['tool_info'],
  )
  res = await adapter_model.enhanced_chat_completions(chat_completion_req)
  tool_calls = res['choices'][0]['message']['tool_calls']
  langchain_tc_list = []
  if tool_calls:
    for tc in tool_calls:
      if isinstance(tc, dict):
        # Already a dict from reparse_response
        langchain_tc_list.append({
          "id": tc["id"],
          "name": tc["function"]["name"], 
          "args": tc["function"].get("arguments"), 
        })
      else:
        # OpenAI object from initial_message.tool_calls
        langchain_tc_list.append({
          "id": tc.id,
          "name": tc.function.name,
          "args": tc.function.arguments
        })
      args = langchain_tc_list[-1]['args']
      if args is None: args = {}
      if isinstance(args, str): args = json.loads(args)
      langchain_tc_list[-1]['args'] = args

  message = AIMessage(content=res['choices'][0]['message']['content'],
                      tool_calls=langchain_tc_list,
                      response_metadata={
                          "primary_response": res['choices'][0]['message']['metadata']['primary_response'],
                          "refiner_output": res['choices'][0]['message']['metadata']['refiner_output'],
                      })
  return {'messages': [message]}


async def call_tools_with_data(state: AgentState, config: RunnableConfig):
  """Call tools with tau_bench_data injected from config."""
  tau_bench_data = state["data"]
  last_message = state['messages'][-1]
  tools = config['configurable']['tool_map']

  if not isinstance(last_message, AIMessage) or not last_message.tool_calls: return {}
  msgs = []
  for tc in last_message.tool_calls:
    name = tc["name"]
    args = tc["args"]
    try:
      obs = tools[name].invoke(data=tau_bench_data, **args)
    except Exception as e:
      obs = f'Error: {e}'
    msgs.append(ToolMessage(tool_call_id=tc["id"], name=name, content=obs))
  return {'messages': msgs, 'data': tau_bench_data}


def should_continue_user(state: AgentState, config: RunnableConfig) -> Literal["agent", END]:
  last_message = state["messages"][-1]
  if last_message.type == "tool": return END
  if last_message.type == 'human' and '###STOP###' in last_message.content: return END
  return 'agent'


def should_continue(state: AgentState, config: RunnableConfig) -> Literal["tools", "user", END]:
  """
    Determine whether to continue with tool calls, user simulation, or end the conversation.
    
    This function implements Tau Bench stop logic with user simulation:
    1. If the last message is a tool message (LLM call failed)
    2. If maximum assistant turns have been reached
    3. If user says "###STOP###" (task satisfaction)
    4. If terminate tools are called (e.g., transfer_to_human_agents)
    5. If there are tool calls -> go to tools
    6. If no tool calls -> go to user simulation
    """
  terminate_tools = config["configurable"].get("terminate_tools", ["transfer_to_human_agents"])
  last_message = state["messages"][-1]

  num_assistant_turns = 0
  for message in state["messages"]:
    if message.type == "ai": num_assistant_turns += 1

  # LLM call failed, e.g: max response length exceeded
  if last_message.type == "tool": return END

  # Look for "###STOP###" in the last human messages
  for message in reversed(state["messages"]):
    if message.type == "human":
      if "###STOP###" in message.content: return END
      else: break

  # Check if the last AI message has tool calls
  if last_message.type == "ai":
    if last_message.tool_calls:
      # Check if any tool call is a terminate tool
      for tool_call in last_message.tool_calls:
        if tool_call["name"] in terminate_tools: return END
      return "tools"
    else:
      return "user"
  return END


class SurgicalTauAgentLoop():

  def __init__(self):
    print("Performing class-level SurgicalTauAgentLoop initialization")
    self.tools_map = {tool.get_info()["function"]["name"]: tool for tool in ALL_TOOLS}
    self.tools_info = [tool.get_info() for tool in ALL_TOOLS]
    self.graph = self.build_graph()

  def build_graph(self) -> CompiledStateGraph:
    """
        Build the LangGraph workflow for the Tau Bench agent with surgical refinement.
        
        The graph consists of:
        - agent: The main model node that processes messages and decides on tool calls
        - tools: The tool execution node that handles tool invocations
        - user: The user simulation node that generates user responses
        
        Returns:
            StateGraph: The compiled graph ready for execution
        """
    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("agent", call_model)
    workflow.add_node("tools", call_tools_with_data)
    workflow.add_node("user", call_user_simulator)

    # Set entry point
    workflow.set_entry_point("agent")

    # Add conditional edges from agent
    workflow.add_conditional_edges(
        "user",
        should_continue_user,
        {
            "agent": "agent",
            END: END,
        },
    )
    workflow.add_conditional_edges(
        "agent",
        should_continue,
        {
            "tools": "tools",
            "user": "user",
            END: END,
        },
    )

    # Add edges back to agent
    workflow.add_edge("tools", "agent")

    # Compile the graph
    graph = workflow.compile()
    return graph

  async def run(self, refiner_system_prompt, user_instruction, **kwargs):
    """
    Run the Tau Bench agent loop with surgical adapter.
    Returns:
      - messages: list[BaseMessage]
      - final_db_state_hash: str
    """
    # Parse the raw prompt to extract the user content
    user_simulator = GPT4UserSimulator(model='qwen25-32b')
    initial_user_message = await user_simulator.reset(user_instruction)

    tau_bench_data = load_tau_bench_retail_data()
    messages = [SystemMessage(content=WIKI), HumanMessage(content=initial_user_message)]

    # Configuration for the graph execution
    config = {
        "configurable": {
            "refiner_system_prompt": refiner_system_prompt,
            "tool_map": self.tools_map,
            "tool_info": self.tools_info,
            "terminate_tools": ["transfer_to_human_agents"],
            "user_simulator": user_simulator,
            "agent_loop": self,
        },
        "recursion_limit": 100,
    }

    # Execute the graph with the input messages
    state = await self.graph.ainvoke(input={"messages": messages, "data": tau_bench_data}, config=config)
    # convert messages into refiner format
    for i in range(len(state['messages'])-1, -1, -1):
      if state['messages'][i].type == "ai": break
    openai_messages = convert_to_openai_messages(state['messages'][:i+1])
    refiner_messages = adapter_model.create_refiner_messages(openai_messages, None, None)

    final_db_state_hash = get_data_hash(state['data'])
    return refiner_messages, final_db_state_hash
